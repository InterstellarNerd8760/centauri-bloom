"""One canonical training engine for the Bloom Colab notebook."""
import json
import math
import random
import shutil
import time
from pathlib import Path

from bloom.notebook_workflow import parent_total, pick_device, save_corpus, restore_corpus, sha256
from bloom.trainer_data import RECIPES, INSTRUCT_MIX, INSTRUCT_MIXES, PRETRAIN_CONTINUE_BUDGETS, encode_pairs, needs_jaron, prepare, stream_instruct_source
from bloom.rft import (
    MAX_NEW_TOKENS, RFT_LR, RFT_TEMPERATURE,
    REPLAY_FRACTION, SAMPLES_PER_PROMPT, STAGES, chat_parent_revisions, evaluate_locked,
    generate_completions, is_chat_parent, load_locked_eval, build_rft_prompts,
    score_prompt_completions, yield_report,
)

REPO_ID = "Centauri-Bloom/Bloom-Text-0.1"
TEXT_REPOS = {"14M": REPO_ID, "50M": "Centauri-Bloom/Bloom-Text-0.2", "98M": "Centauri-Bloom/Bloom-Text-0.3"}
CHAT_REPOS = {"14M": "Centauri-Bloom/Bloom-Chat-0.1", "50M": "Centauri-Bloom/Bloom-Chat-0.2", "98M": "Centauri-Bloom/Bloom-Chat-0.3"}
TARGET_REPOS = TEXT_REPOS
CONFIG_50M = "configs/bloom-0.2-50m.json"
CONFIG_98M = "configs/bloom-0.3-98m.json"
PARAM_COUNT_50M = 54_807_040
PARAM_COUNT_98M = 98_425_344
PRETRAIN_CONTINUE_STAGE = "pretrain-continue"
PRETRAIN_CONTINUE_LR = 1e-4

def is_pretrain_recipe(recipe):
    return recipe in RECIPES and RECIPES[recipe][0] != "instruction-tuning"

def text_pr_base_revision(target_repo_id, model_size, parent_run_dir, parent_revision, target_main_sha):
    """Choose the Hugging Face PR base for a text-repo candidate.

    Instruction fine-tunes upload to a Chat repo, so the caller already passes
    that repo's main SHA as target_main_sha. For 14M, and for a 50M parent that
    already is main, the parent SHA is the PR base. An unmerged 50M parent
    such as refs/pr/1 must not become the base: submit_candidate compares the
    base to current main and would refuse the upload.
    """
    if parent_run_dir:
        return target_main_sha
    if target_repo_id == TEXT_REPOS[model_size] and (parent_revision == target_main_sha or target_main_sha is None):
        return parent_revision
    return target_main_sha

def target_repo(model_size, recipe, stage="sft"):
    """Pretraining stays on Bloom-Text-*; 50M instruction, the open instruct mix, and RFT use Bloom-Chat-*."""
    stage = stage or "sft"
    if stage in ("rft", "rft-baseline"):
        if model_size != "50M":
            raise ValueError("Rejection sampling is implemented for Bloom-Chat-0.2 (50M) only.")
        return CHAT_REPOS["50M"]
    if model_size not in TEXT_REPOS or recipe not in RECIPES:
        raise ValueError("Choose 14M, 50M or 98M and a known dataset.")
    track, _ = RECIPES[recipe]
    if track == "instruction-tuning" and (model_size in ("50M", "98M") or recipe in INSTRUCT_MIXES):
        return CHAT_REPOS[model_size]
    return TEXT_REPOS[model_size]

def uses_chat_repo(model_size, recipe):
    return target_repo(model_size, recipe) in CHAT_REPOS.values()

def collate_instruction(batch):
    import torch
    x,y = (torch.stack([b[i] for b in batch]) for i in (0,1))
    n = int(torch.where(y != -100)[1].max())+1
    return x[:,:n].contiguous(),y[:,:n].contiguous()

def evaluate(model, loader, device, max_batches=32):
    import torch
    from torch.nn import functional as F
    from itertools import islice
    model.eval()
    total,count = 0.,0
    with torch.no_grad():
        for x,y in islice(loader,max_batches):
            x,y = x.to(device),y.to(device)
            with torch.amp.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
                loss = F.cross_entropy(model(x).flatten(0,1),y.flatten(),reduction="sum")
            total += loss.item()
            count += int((y != -100).sum())
    if not count or not math.isfinite(total):
        raise RuntimeError("Empty or nonfinite validation loss.")
    return total/count,count

def generate_samples(model,tok,context,eot,device):
    import torch
    prompts = ["Hello","The Earth orbits","Once upon a time",
               "User: What is Earth?\nAssistant:",
               "User: What is 12 times 5?\nAssistant:",
               "User: Write a Python function that adds two numbers.\nAssistant:"]
    model.eval()
    results = {}
    with torch.no_grad():
        for prompt in prompts:
            ids = tok.encode(prompt).ids or [eot]
            new = []
            for _ in range(32):
                x = torch.tensor([ids[-context:]],device=device,dtype=torch.long)
                nxt = int(model(x)[0,-1].argmax())
                if nxt == eot:
                    break
                ids.append(nxt)
                new.append(nxt)
            results[prompt] = tok.decode(new)
    return results

def load_model_config(path):
    raw = json.loads(Path(path).read_text())
    return {k: raw[k] for k in ("vocab_size", "context", "width", "heads", "layers")}

def _move_optimizer(opt, device):
    import torch
    for state in opt.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)

def train_model(model, train_loader, val_loader, source_loaders, device, steps, grad_accum,
                lr, seed, checkpoint, samples, max_eval_batches=32, start_step=0,
                optimizer_file=None, token_counts=None):
    """Train; optionally resume weights/optimizer already loaded by the caller."""
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    random.seed(seed)
    before,count = evaluate(model,val_loader,device,max_eval_batches)
    source_before = {k:evaluate(model,v,device,max_eval_batches)[0] for k,v in source_loaders.items()}
    before_samples = samples()
    print("Eval loss:",round(before,4),"| evaluated tokens:",count,flush=True)
    print(json.dumps(before_samples,indent=2),flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,betas=(0.9,0.95),weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda",enabled=device=="cuda")
    if start_step:
        if optimizer_file and Path(optimizer_file).is_file():
            state = torch.load(optimizer_file, map_location="cpu", weights_only=False)
            if int(state.get("step", -1)) != int(start_step):
                raise RuntimeError("Optimizer checkpoint step mismatch.")
            opt.load_state_dict(state["opt"])
            _move_optimizer(opt, device)
            if device == "cuda" and "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            print("Restored optimizer at step", start_step, flush=True)
        else:
            print("Resuming weights without optimizer state at step", start_step, flush=True)
    it = iter(train_loader)
    inputs = targets = updates = 0
    if token_counts:
        inputs, targets, updates = (int(v) for v in token_counts)
    warmup = min(50,max(1,steps//10))
    t0 = time.monotonic()
    for step in range(start_step+1,steps+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        progress = max(0,step-warmup)/max(1,steps-warmup)
        rate = lr*step/warmup if step<=warmup else lr*(0.1+0.9*0.5*(1+math.cos(math.pi*progress)))
        for pg in opt.param_groups:
            pg["lr"] = rate
        batches = []
        for _ in range(grad_accum):
            b = next(it,None)
            if b is None:
                it = iter(train_loader)
                b = next(it)
            batches.append(b)
        target_count = sum(int((y!=-100).sum()) for _,y in batches)
        if not target_count:
            raise RuntimeError("No supervised tokens in optimizer batch.")
        loss_sum = 0.
        for x,y in batches:
            # Last supervised position is the last real input; exclude padding.
            positions = torch.arange(y.shape[1]).expand_as(y)
            inputs += int((positions.masked_fill(y==-100,-1).max(dim=1).values+1).sum())
            targets += int((y!=-100).sum())
            x,y = x.to(device),y.to(device)
            with torch.amp.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
                loss = F.cross_entropy(model(x).flatten(0,1),y.flatten(),reduction="sum")/target_count
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss; saved checkpoints retained.")
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=device!="cuda")
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        updates += int(scaler.get_scale()>=old_scale)
        if step==1 or step%50==0 or step==steps:
            elapsed = time.monotonic()-t0
            print(f"step {step}/{steps} | loss {loss_sum:.4f} | input tokens {inputs:,} | {elapsed:.1f}s",flush=True)
        if step%500==0 or step==steps:
            checkpoint(step,inputs,targets,updates,loss_sum,time.monotonic()-t0)
            if optimizer_file:
                tmp = Path(optimizer_file).with_suffix(".tmp")
                torch.save({"opt":opt.state_dict(),"scaler":scaler.state_dict(),"step":step}, tmp)
                tmp.replace(Path(optimizer_file))
    after,count_after = evaluate(model,val_loader,device,max_eval_batches)
    source_after = {k:evaluate(model,v,device,max_eval_batches)[0] for k,v in source_loaders.items()}
    report = {"parent_val_loss":before,"candidate_val_loss":after,"evaluated_target_tokens":count_after,
              "parent_source_val_losses":source_before,"candidate_source_val_losses":source_after,
              "parent_samples":before_samples,"candidate_samples":samples(),
              "note":"Same validation windows and greedy qualitative prompts; prior training overlap possible. Not a scored benchmark."}
    return report


def load_local_parent(path, model_size, repo_dir):
    """Load a completed trainer run folder as a parent checkpoint."""
    from bloom.model import Config
    from bloom.checkpoint import config_hash
    path = Path(path)
    metrics_path, config_path = path/"metrics.json", path/"config.json"
    if not metrics_path.is_file() or not config_path.is_file() or not (path/"tokenizer.json").is_file():
        raise RuntimeError("PARENT_RUN_DIR must contain metrics.json, config.json, and tokenizer.json.")
    pm = json.loads(metrics_path.read_text())
    cfg = Config(**json.loads(config_path.read_text()))
    steps = pm.get("additional_steps", pm.get("step"))
    weights = path/f"step-{int(steps):06d}.safetensors"
    if not weights.is_file():
        weights = path/"model.safetensors"
    if not weights.is_file():
        raise RuntimeError("PARENT_RUN_DIR has no completed SafeTensors weights.")
    digest = pm.get("weights_sha256")
    if not digest or sha256(weights)!=digest:
        raise ValueError("PARENT_RUN_DIR weights hash mismatch.")
    if config_hash(cfg)!=pm.get("config_sha256"):
        raise ValueError("PARENT_RUN_DIR config hash mismatch.")
    if model_size=="50M":
        expected = load_model_config(Path(repo_dir)/CONFIG_50M)
        shape = (cfg.vocab_size,cfg.context,cfg.width,cfg.heads,cfg.layers)
        want = tuple(expected[k] for k in ("vocab_size","context","width","heads","layers"))
        if shape!=want:
            raise ValueError("PARENT_RUN_DIR is not the 50M Bloom-0.2 config.")
        if pm.get("parameters") not in (None, PARAM_COUNT_50M):
            raise ValueError("PARENT_RUN_DIR is not a 54.8M checkpoint.")
    elif model_size=="98M":
        expected = load_model_config(Path(repo_dir)/CONFIG_98M)
        shape = (cfg.vocab_size,cfg.context,cfg.width,cfg.heads,cfg.layers)
        want = tuple(expected[k] for k in ("vocab_size","context","width","heads","layers"))
        if shape!=want:
            raise ValueError("PARENT_RUN_DIR is not the 98M Bloom-0.3 config.")
        if pm.get("parameters") not in (None, PARAM_COUNT_98M):
            raise ValueError("PARENT_RUN_DIR is not a 98.4M checkpoint.")
    elif (cfg.width, cfg.layers)==(640, 10):
        raise ValueError("PARENT_RUN_DIR looks like the 50M model; set MODEL to 50M.")
    revision = "local:"+path.name+":"+digest
    return path, cfg, pm, weights, revision

def load_hub_parent(api, repo, token=None, revision=None):
    """Load weights from a Hugging Face model repo, optionally a PR or other revision."""
    from huggingface_hub import snapshot_download
    from bloom.model import Config
    try:
        info = api.model_info(repo, revision=revision) if revision else api.model_info(repo)
        resolved = info.sha
    except Exception as exc:
        if revision:
            raise RuntimeError(
                "Could not load %s at revision %s. Check PARENT_HF_REPO and PARENT_HF_REVISION, or set PARENT_RUN_DIR."
                % (repo, revision)
            ) from exc
        raise RuntimeError(
            "Could not load %s. Set PARENT_HF_REVISION (for example refs/pr/1) or PARENT_RUN_DIR, or wait until that repo has merged weights."
            % repo
        ) from exc
    if not resolved:
        raise RuntimeError("Parent revision unavailable: "+repo)
    pin = revision or resolved
    parent = Path(snapshot_download(repo,revision=pin,token=token,
                   allow_patterns=["config.json","tokenizer.json","metrics.json","model.safetensors"]))
    if not (parent/"model.safetensors").is_file() or not (parent/"metrics.json").is_file() or not (parent/"config.json").is_file():
        raise RuntimeError(
            "%s revision %s does not have complete weights. Set PARENT_HF_REVISION to a candidate PR such as refs/pr/1, or PARENT_RUN_DIR to the completed run folder."
            % (repo, pin)
        )
    pm = json.loads((parent/"metrics.json").read_text())
    cfg = Config(**json.loads((parent/"config.json").read_text()))
    return parent, cfg, pm, parent/"model.safetensors", resolved

def run_training(api, recipe, steps, repo_dir, out_dir, jaron_path=None, recover=False,
                 model_size="14M", device=None, parent_run_dir=None,
                 parent_hf_repo=None, parent_hf_revision=None, stage="sft",
                 rft_mode="pilot", rft_train=False, rft_samples=None,
                 rft_max_new=None, rft_temperature=None, gsm8k_rows=None, locked_eval=False):
    """locked_eval: for 50M instruction tuning, also score parent and candidate on the locked eval
    (greedy, KV-cached) and record both summaries in evaluation.json and metrics.json."""
    import torch
    from torch.utils.data import DataLoader
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from bloom.model import Bloom,Config
    from bloom.checkpoint import config_hash,load_weights,save_weights
    stage = stage or "sft"
    if stage not in STAGES:
        raise ValueError("STAGE must be sft, pretrain-continue, rft, or rft-baseline.")
    if stage in ("rft", "rft-baseline"):
        if stage == "rft" and not rft_train:
            if type(steps) is not int or not 0 <= steps <= 10000:
                raise ValueError("Choose a step budget between 0 and 10,000 for a yield-only RFT pilot.")
        elif type(steps) is not int or not 1 <= steps <= 10000:
            raise ValueError("Choose 14M or 50M, a known dataset, and 1–10,000 steps.")
        return run_rft_training(
            api, recipe, steps, repo_dir, out_dir, jaron_path=jaron_path, recover=recover,
            model_size=model_size, device=device, parent_run_dir=parent_run_dir,
            parent_hf_repo=parent_hf_repo, parent_hf_revision=parent_hf_revision,
            stage=stage, rft_mode=rft_mode, rft_train=rft_train, rft_samples=rft_samples,
            rft_max_new=rft_max_new, rft_temperature=rft_temperature, gsm8k_rows=gsm8k_rows)
    if model_size not in TEXT_REPOS or recipe not in RECIPES or type(steps) is not int or not 1<=steps<=10000:
        raise ValueError("Choose 14M or 50M, a known dataset, and 1–10,000 steps.")
    if stage == PRETRAIN_CONTINUE_STAGE:
        if model_size != "50M":
            raise ValueError("pretrain-continue is implemented for Bloom-Text-0.2 (50M) only.")
        if not is_pretrain_recipe(recipe):
            raise ValueError("pretrain-continue needs a pretraining dataset, not an instruction mix.")
    if parent_run_dir and (parent_hf_repo or parent_hf_revision):
        raise ValueError("Set PARENT_RUN_DIR or PARENT_HF_REPO/PARENT_HF_REVISION, not both.")
    if ((parent_run_dir or parent_hf_repo or parent_hf_revision)
            and model_size=="50M" and is_pretrain_recipe(recipe)
            and stage != PRETRAIN_CONTINUE_STAGE):
        raise ValueError("PARENT_RUN_DIR and PARENT_HF_* are for instruction fine-tuning or pretrain-continue, not from-scratch pretraining. Set STAGE to pretrain-continue to resume Bloom-Text-0.2.")
    device = device or pick_device()
    if device not in ("cuda","mps","cpu"):
        raise ValueError("Unsupported device.")
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device=="mps":
        mps = getattr(torch.backends,"mps",None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS is not available.")
    out = Path(out_dir)
    completed = (out/"metrics.json").exists()
    has_partial = (out/"partial.json").exists() or (out/"partial.safetensors").exists()
    if completed:
        if recover:
            from bloom.notebook_workflow import repair_completed_metrics
            metrics = repair_completed_metrics(out, steps=steps)
            if metrics.get("dataset") not in (None, recipe):
                raise RuntimeError("Completed run dataset differs from the current notebook settings.")
            if metrics.get("model_size", "14M") != model_size:
                raise RuntimeError("Completed run model size differs from the current notebook settings.")
            if metrics.get("additional_steps") != steps:
                raise RuntimeError("Completed run step count differs from STEPS after repair.")
            print("Completed run found; skipping training:", out, flush=True)
            return metrics
        raise RuntimeError("This run already completed. Use upload recovery if you need to submit the PR.")
    if has_partial and not recover:
        raise RuntimeError("This run has checkpoints. Set RECOVER_RUN_DIR to this folder to resume, or start a new run.")
    out.mkdir(parents=True,exist_ok=True)
    track,_ = RECIPES[recipe]
    instruction = track=="instruction-tuning"
    from_scratch = model_size in ("50M", "98M") and not instruction and stage != PRETRAIN_CONTINUE_STAGE
    target_repo_id = target_repo(model_size, recipe)
    # Always read the canonical 14M tokenizer; never write back to Bloom-Text-0.1.
    tokenizer_revision = api.model_info(REPO_ID).sha
    if not tokenizer_revision:
        raise RuntimeError("Canonical tokenizer revision unavailable.")
    tokenizer_root = Path(snapshot_download(REPO_ID,revision=tokenizer_revision,token=api.token,
                   allow_patterns=["config.json","tokenizer.json","metrics.json","model.safetensors"]))
    tok = Tokenizer.from_file(str(tokenizer_root/"tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    parent = tokenizer_root
    target_revision = None
    if from_scratch:
        cfg = Config(**load_model_config(Path(repo_dir)/CONFIG_98M if model_size=="98M" else CONFIG_50M))
        if eot is None or tok.get_vocab_size()!=cfg.vocab_size:
            raise ValueError("Tokenizer/config verification failed.")
        seed = 47
        torch.manual_seed(seed)
        model = Bloom(cfg)
        with torch.no_grad():
            torch.nn.init.normal_(model.tokens.weight, mean=0.0, std=0.02)
            torch.nn.init.normal_(model.positions.weight, mean=0.0, std=0.02)
        try:
            revision = api.model_info(target_repo_id).sha
        except Exception:
            revision = None
        target_revision = revision
        pm = {"step":0,"weights_sha256":None,"train_tokens":0}
        batch_size,grad_accum,lr = 8,4,3e-4
        params_expected = PARAM_COUNT_98M if model_size=="98M" else PARAM_COUNT_50M
    else:
        if parent_run_dir:
            parent, cfg, pm, weight_path, revision = load_local_parent(parent_run_dir, model_size, repo_dir)
            tok = Tokenizer.from_file(str(parent/"tokenizer.json"))
            eot = tok.token_to_id("<|endoftext|>")
        elif parent_hf_repo or parent_hf_revision:
            hub_repo = parent_hf_repo or TEXT_REPOS[model_size]
            if model_size in ("50M", "98M") and hub_repo in {TEXT_REPOS["14M"], CHAT_REPOS["14M"]}:
                raise ValueError("%s instruction tuning cannot start from Bloom 0.1." % model_size)
            parent, cfg, pm, weight_path, revision = load_hub_parent(
                api, hub_repo, token=api.token, revision=parent_hf_revision or None)
            if (parent/"tokenizer.json").is_file():
                tok = Tokenizer.from_file(str(parent/"tokenizer.json"))
                eot = tok.token_to_id("<|endoftext|>")
        elif model_size in ("50M", "98M"):
            parent, cfg, pm, weight_path, revision = load_hub_parent(api, TEXT_REPOS[model_size], token=api.token)
        else:
            revision = tokenizer_revision
            pm = json.loads((parent/"metrics.json").read_text())
            cfg = Config(**json.loads((parent/"config.json").read_text()))
            weight_path = parent/"model.safetensors"
        if eot is None or tok.get_vocab_size()!=cfg.vocab_size or config_hash(cfg)!=pm["config_sha256"]:
            raise ValueError("Parent tokenizer/config verification failed.")
        seed = 47+int(pm["step"])
        torch.manual_seed(seed)
        model = Bloom(cfg)
        model.load_state_dict(load_weights(weight_path,pm["weights_sha256"],model.state_dict()),strict=True)
        if model_size in ("50M", "98M"):
            batch_size,grad_accum = 8,4
            lr = PRETRAIN_CONTINUE_LR if stage==PRETRAIN_CONTINUE_STAGE else 5e-5
            params_expected = PARAM_COUNT_98M if model_size=="98M" else PARAM_COUNT_50M
        else:
            batch_size,grad_accum,lr = 16,2,5e-5
            params_expected = None
        try:
            target_main = api.model_info(target_repo_id).sha
        except Exception:
            target_main = None
        target_revision = text_pr_base_revision(
            target_repo_id, model_size, parent_run_dir, revision, target_main)
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    if params_expected is not None and params!=params_expected:
        raise RuntimeError(f"%sM config produced {params} parameters, expected {params_expected}." % model_size[:-1])
    print("Model:",model_size,"| target:",target_repo_id,"| device:",device,
          "| revision:",revision,"| parent step:",pm["step"],"| parameters:",f"{params:,}",flush=True)
    if from_scratch:
        settings = {"recipe":recipe,"steps":steps,"model_size":model_size,
                    "tokenizer_revision":tokenizer_revision,"target_revision":revision,
                    "seed":seed,"batch_size":batch_size,"grad_accum":grad_accum,
                    "learning_rate":lr,"tokenizer_sha256":sha256(parent/"tokenizer.json")}
        cache_revision = tokenizer_revision
    elif uses_chat_repo(model_size, recipe) or parent_run_dir or stage==PRETRAIN_CONTINUE_STAGE:
        settings = {"recipe":recipe,"steps":steps,"model_size":model_size,
                    "parent_revision":revision,"target_repo":target_repo_id,
                    "target_revision":target_revision,"parent_run_dir":str(parent_run_dir or ""),
                    "parent_hf_repo":parent_hf_repo or "","parent_hf_revision":parent_hf_revision or "",
                    "seed":seed,"batch_size":batch_size,"grad_accum":grad_accum,
                    "learning_rate":lr,"tokenizer_sha256":sha256(parent/"tokenizer.json")}
        cache_revision = revision
    else:
        settings = {"recipe":recipe,"steps":steps,"parent_revision":revision,"seed":seed,"batch_size":batch_size,
                    "grad_accum":grad_accum,"learning_rate":lr,"tokenizer_sha256":sha256(parent/"tokenizer.json")}
        cache_revision = revision
    settings_path = out/"run-settings.json"
    cache = out/"processed-corpus.npz"
    provenance = out/"data-provenance.json"
    start_step = 0
    token_counts = None
    restored_optimizer = False
    if recover:
        if not settings_path.is_file() or json.loads(settings_path.read_text())!=settings:
            raise RuntimeError("Recovery settings/parent differ from saved run.")
        t,v,sources = restore_corpus(cache,cache_revision,cfg.context,cfg.vocab_size)
        if not provenance.is_file():
            raise RuntimeError("Missing corpus provenance.")
        if has_partial:
            if not (out/"partial.json").is_file() or not (out/"partial.safetensors").is_file():
                raise RuntimeError("Incomplete partial checkpoint; keep the files and inspect them before retrying.")
            latest_partial = json.loads((out/"partial.json").read_text())
            start_step = int(latest_partial["additional_steps"])
            if start_step>=steps:
                raise RuntimeError("This run already reached the requested step count.")
            model.load_state_dict(load_weights(out/"partial.safetensors",latest_partial["weights_sha256"],model.state_dict()),strict=True)
            token_counts = (latest_partial["train_tokens"],latest_partial["supervised_target_tokens"],
                            latest_partial["optimizer_updates"])
            restored_optimizer = (out/"partial-optimizer.pt").is_file()
            print("Resuming from step",start_step,"| optimizer state:",restored_optimizer,flush=True)
    else:
        if settings_path.exists():
            raise RuntimeError("Run directory already initialized. Use recovery or a new folder.")
        settings_path.write_text(json.dumps(settings,indent=2))
        continue_budgets = PRETRAIN_CONTINUE_BUDGETS.get(recipe) if stage==PRETRAIN_CONTINUE_STAGE else None
        t,v,sources,meta = prepare(recipe,repo_dir,tok,cfg.context,eot,seed,jaron_path,budgets=continue_budgets)
        provenance.write_text(json.dumps(meta,indent=2))
        save_corpus(cache,t,v,cache_revision,{k:DataLoader(s) for k,s in sources.items()})
    shutil.copyfile(parent/"tokenizer.json",out/"tokenizer.json")
    (out/"config.json").write_text(json.dumps(cfg.__dict__,indent=2,sort_keys=True))
    collate = collate_instruction if instruction else None
    train = DataLoader(t,batch_size=batch_size,shuffle=True,drop_last=True,collate_fn=collate,
                       generator=torch.Generator().manual_seed(seed))
    # Fixed random validation order avoids evaluating only the first corpus in a mixture.
    val = DataLoader(v,batch_size=batch_size,shuffle=False,collate_fn=collate,
                     sampler=torch.randperm(len(v),generator=torch.Generator().manual_seed(seed)).tolist())
    source_loaders = {k:DataLoader(s,batch_size=batch_size,shuffle=False) for k,s in sources.items()}
    if not len(train):
        raise RuntimeError("Too few training examples.")
    print("Dataset:",recipe,"| train examples/windows:",len(t),"| validation:",len(v),flush=True)
    latest = {}
    def checkpoint(step,inputs,targets,updates,loss,elapsed):
        partial = out/"partial.safetensors"
        tmp = out/"partial.tmp"
        digest = save_weights(tmp,model.state_dict(),model.state_dict())
        tmp.replace(partial)
        latest.update({"additional_steps":step,"train_tokens":inputs,"supervised_target_tokens":targets,
                       "optimizer_updates":updates,"last_train_loss":loss,"elapsed_seconds":elapsed,
                       "weights_sha256":digest})
        (out/"partial.json").write_text(json.dumps(latest,indent=2))
        print("Saved step",step,"to",out,flush=True)
    do_locked = bool(locked_eval) and instruction and model_size=="50M"
    parent_locked = None
    if do_locked:
        from bloom.policy_eval import evaluate_locked_fast
        if start_step==0:
            parent_locked = evaluate_locked_fast(model,tok,eot,device,repo_dir=repo_dir)["summary"]
            print("Parent locked eval:",json.dumps(parent_locked),flush=True)
        else:
            print("Resumed mid-run: parent locked eval skipped (weights already changed).",flush=True)
    report = train_model(model,train,val,source_loaders,device,steps,grad_accum,lr,seed,checkpoint,
                         lambda:generate_samples(model,tok,cfg.context,eot,device),
                         start_step=start_step,optimizer_file=str(out/"partial-optimizer.pt"),
                         token_counts=token_counts)
    report["parent_revision"] = revision
    if do_locked:
        candidate_locked = evaluate_locked_fast(model,tok,eot,device,repo_dir=repo_dir)["summary"]
        print("Candidate locked eval:",json.dumps(candidate_locked),flush=True)
        report["parent_locked_eval"] = parent_locked
        report["candidate_locked_eval"] = candidate_locked
    (out/"evaluation.json").write_text(json.dumps(report,indent=2))
    previous = parent_total(pm)
    if from_scratch:
        cumulative = latest["train_tokens"]
        step_total = steps
        train_scope = "this from-scratch run only; non-padding input tokens"
        cumulative_scope = "non-padding exposures in this 50M run; repeats included"
    else:
        cumulative = previous+latest["train_tokens"] if previous is not None else None
        step_total = int(pm["step"])+steps
        train_scope = "this continuation only; non-padding input tokens"
        cumulative_scope = "reported prior plus this run's non-padding exposures; repeats included"
    metrics = {**latest,"run_name":out.name,"step":step_total,
               "step_scope":"attempted optimizer steps; see optimizer_updates",
               "parent_revision":revision,"parent_weights_sha256":pm["weights_sha256"],
               "parent_reported_train_tokens":pm.get("train_tokens"),
               "parameters":params,"config_sha256":config_hash(cfg),
               "train_tokens_scope":train_scope,
               "cumulative_train_tokens":cumulative,
               "cumulative_train_tokens_scope":cumulative_scope,
               "training_track":track,"dataset":recipe,"device":device,
               "model_size":model_size,"target_repo":target_repo_id,"target_revision":target_revision,
               "validation_loss_scope":"response targets only" if instruction else "next-token targets",
               "val_loss":report["candidate_val_loss"],"parent_val_loss_same_windows":report["parent_val_loss"],
               "source_val_losses":report["candidate_source_val_losses"],
               "train_examples":len(t),"validation_examples":len(v),"seed":seed,"learning_rate":lr,
               "batch_size":batch_size,"grad_accum":grad_accum,
               "optimizer_state_restored":restored_optimizer,"use_tinystories":"TinyStories" in recipe,
               "stage":stage,
               "data_provenance_sha256":sha256(provenance),"evaluation_sha256":sha256(out/"evaluation.json")}
    if from_scratch:
        metrics["init"] = "random"
        metrics["tokenizer_source"] = REPO_ID
        metrics["tokenizer_revision"] = tokenizer_revision
    elif stage==PRETRAIN_CONTINUE_STAGE:
        metrics["init"] = "continued-from-parent"
    if instruction:
        metrics["prompt_format"] = "User: {prompt}\\nAssistant:"
    if do_locked:
        metrics["parent_locked_eval"] = report["parent_locked_eval"]
        metrics["candidate_locked_eval"] = report["candidate_locked_eval"]
        metrics["locked_eval_sha256"] = report["candidate_locked_eval"]["eval_sha256"]
    # Final checkpoint is the last saved step; no duplication of the large file.
    (out/"partial.safetensors").replace(out/f"step-{steps:06d}.safetensors")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,sort_keys=True,allow_nan=False))
    (out/"partial.json").unlink()
    print(json.dumps(report,indent=2),flush=True)
    print("COMPLETED:",out,"| step",metrics["step"],"| input tokens",metrics["train_tokens"],flush=True)
    return metrics


def load_chat_parent(api, model_size, repo_dir, parent_run_dir=None, parent_hf_repo=None,
                     parent_hf_revision=None, token=None):
    """Load Bloom-Chat-0.2. Prefer refs/pr/1, then main. Never writes to the parent."""
    expected = CHAT_REPOS[model_size]
    if parent_run_dir and (parent_hf_repo or parent_hf_revision):
        raise ValueError("Set PARENT_RUN_DIR or PARENT_HF_REPO/PARENT_HF_REVISION, not both.")
    if parent_run_dir:
        parent, cfg, pm, weights, revision = load_local_parent(parent_run_dir, model_size, repo_dir)
        if not is_chat_parent(pm, model_size):
            raise ValueError(
                "RFT must start from Bloom-Chat-0.2, not a text or pretrain checkpoint. "
                "The original Chat-0.2 weights are left untouched.")
        return parent, cfg, pm, weights, revision, "local"
    repo = parent_hf_repo or expected
    if repo != expected:
        raise ValueError(
            "RFT starts from %s, not %s. Set PARENT_HF_REPO to %s and PARENT_HF_REVISION "
            "to refs/pr/1 (falls back to main if that PR is already merged)."
            % (expected, repo, expected))
    last_err = None
    for rev in chat_parent_revisions(parent_hf_revision):
        try:
            parent, cfg, pm, weights, resolved = load_hub_parent(api, repo, token=token, revision=rev)
            print("Loaded chat parent:", repo, "| requested:", rev, "| resolved:", resolved, flush=True)
            return parent, cfg, pm, weights, resolved, rev
        except Exception as exc:
            last_err = exc
            print("Chat parent not available at", repo, rev, ":", exc, flush=True)
    raise RuntimeError(
        "Could not load %s at %s. Last error: %s"
        % (repo, ", ".join(chat_parent_revisions(parent_hf_revision)), last_err))


def _load_gsm8k_rows(tok, context, eot, gsm8k_rows=None):
    if gsm8k_rows is not None:
        return list(gsm8k_rows), {"name": "GSM8K", "note": "provided rows"}
    rows, meta = stream_instruct_source("GSM8K", tok, context, eot)
    return rows, meta


def run_rft_training(api, recipe, steps, repo_dir, out_dir, jaron_path=None, recover=False,
                     model_size="50M", device=None, parent_run_dir=None, parent_hf_repo=None,
                     parent_hf_revision=None, stage="rft", rft_mode="pilot", rft_train=False,
                     rft_samples=None, rft_max_new=None, rft_temperature=None, gsm8k_rows=None):
    """Rejection-sampling pilot/full run or an SFT baseline on the locked eval.

    New weights, if any, are written only to out_dir and later a Hugging Face PR.
    The Chat-0.2 parent directory and its hub files are never overwritten.
    """
    import torch
    from torch.utils.data import DataLoader
    from tokenizers import Tokenizer
    from bloom.model import Bloom
    from bloom.checkpoint import config_hash, load_weights, save_weights

    if model_size != "50M":
        raise ValueError("Rejection sampling is implemented for Bloom-Chat-0.2 (50M) only.")
    if recipe not in RECIPES:
        raise ValueError("Choose a known dataset.")
    if rft_mode not in ("pilot", "full"):
        raise ValueError("RFT_MODE must be pilot or full.")
    if RECIPES[recipe][0] != "instruction-tuning" and stage == "rft-baseline":
        raise ValueError("The SFT baseline uses an instruction dataset, such as the Instruct mix.")
    device = device or pick_device()
    if device not in ("cuda", "mps", "cpu"):
        raise ValueError("Unsupported device.")
    samples_n = SAMPLES_PER_PROMPT if rft_samples is None else int(rft_samples)
    max_new = MAX_NEW_TOKENS if rft_max_new is None else int(rft_max_new)
    temperature = RFT_TEMPERATURE if rft_temperature is None else float(rft_temperature)
    if samples_n < 1 or max_new < 1:
        raise ValueError("RFT sample count and max new tokens must be positive.")

    token = getattr(api, "token", None)
    parent, cfg, pm, weight_path, revision, requested_rev = load_chat_parent(
        api, model_size, repo_dir, parent_run_dir=parent_run_dir, parent_hf_repo=parent_hf_repo,
        parent_hf_revision=parent_hf_revision, token=token)
    # Resolve the chat repo's current main (PR base) without writing to it.
    target_repo_id = CHAT_REPOS[model_size]
    try:
        target_revision = api.model_info(target_repo_id).sha
    except Exception:
        target_revision = None

    tok = Tokenizer.from_file(str(parent / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    if eot is None or tok.get_vocab_size() != cfg.vocab_size:
        raise ValueError("Parent tokenizer/config verification failed.")
    seed = 47 + int(pm.get("step") or 0)
    torch.manual_seed(seed)
    model = Bloom(cfg)
    model.load_state_dict(load_weights(weight_path, pm["weights_sha256"], model.state_dict()), strict=True)
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    if params != PARAM_COUNT_50M:
        raise RuntimeError(f"50M config produced {params} parameters, expected {PARAM_COUNT_50M}.")
    print("Model: 50M | stage:", stage, "| mode:", rft_mode, "| train:", rft_train,
          "| parent:", revision, "| requested:", requested_rev, "| device:", device, flush=True)

    out = Path(out_dir)
    if out.resolve() == Path(parent).resolve():
        raise RuntimeError("Refusing to write RFT outputs into the Chat-0.2 parent folder.")
    completed = (out / "metrics.json").exists()
    if completed:
        if recover:
            from bloom.notebook_workflow import repair_completed_metrics
            metrics = repair_completed_metrics(out, steps=steps if rft_train or stage == "rft-baseline" else 0)
            if metrics.get("stage") != stage or metrics.get("rft_mode") != rft_mode:
                raise RuntimeError("Completed run stage differs from the current notebook settings.")
            print("Completed run found; skipping training:", out, flush=True)
            return metrics
        raise RuntimeError("This run already completed. Use upload recovery if you need to submit the PR.")
    out.mkdir(parents=True, exist_ok=True)

    lr = RFT_LR
    batch_size, grad_accum = 8, 4
    settings = {
        "recipe": recipe, "steps": steps, "model_size": model_size, "stage": stage,
        "rft_mode": rft_mode, "rft_train": bool(rft_train), "rft_samples": samples_n,
        "rft_max_new": max_new, "rft_temperature": temperature,
        "parent_revision": revision, "target_repo": target_repo_id,
        "target_revision": target_revision, "parent_run_dir": str(parent_run_dir or ""),
        "parent_hf_repo": parent_hf_repo or "", "parent_hf_revision": parent_hf_revision or "",
        "requested_parent_revision": requested_rev, "seed": seed, "batch_size": batch_size,
        "grad_accum": grad_accum, "learning_rate": lr,
        "tokenizer_sha256": sha256(parent / "tokenizer.json"),
    }
    settings_path = out / "run-settings.json"
    if recover:
        if not settings_path.is_file() or json.loads(settings_path.read_text()) != settings:
            raise RuntimeError("Recovery settings/parent differ from saved run.")
    elif settings_path.exists():
        raise RuntimeError("Run directory already initialized. Use recovery or a new folder.")
    else:
        settings_path.write_text(json.dumps(settings, indent=2))

    shutil.copyfile(parent / "tokenizer.json", out / "tokenizer.json")
    (out / "config.json").write_text(json.dumps(cfg.__dict__, indent=2, sort_keys=True))

    eval_set = load_locked_eval(repo_dir=repo_dir)
    print("Locked eval:", eval_set["sha256"], "| items:", len(eval_set["items"]), flush=True)
    parent_eval_path = out / "locked-eval-parent.json"
    if recover and parent_eval_path.is_file():
        parent_eval = json.loads(parent_eval_path.read_text())
        print("Loaded saved parent locked-eval.", flush=True)
    else:
        parent_eval = evaluate_locked(model, tok, cfg.context, eot, device, eval_set=eval_set,
                                     repo_dir=repo_dir, max_new=max_new)
        parent_eval_path.write_text(json.dumps(parent_eval, indent=2, allow_nan=False))
        print("Parent locked eval:", json.dumps(parent_eval["summary"], indent=2), flush=True)

    yield_stats = None
    kept_pairs = []
    gsm_meta = None
    if stage == "rft":
        gsm_rows, gsm_meta = _load_gsm8k_rows(tok, cfg.context, eot, gsm8k_rows=gsm8k_rows)
        prompts = build_rft_prompts(rft_mode, gsm8k_rows=gsm_rows, eval_set=eval_set, seed=seed, repo_dir=repo_dir)
        (out / "rft-prompts.json").write_text(json.dumps(prompts, indent=2))
        gen_path = out / "rft-generations.json"
        records = []
        start = 0
        if recover and gen_path.is_file():
            records = json.loads(gen_path.read_text())
            start = len(records)
            print("Resuming generation at prompt", start, "of", len(prompts), flush=True)
        for i in range(start, len(prompts)):
            comps = generate_completions(
                model, tok, [prompts[i]["prompt"]], cfg.context, eot, device,
                n=samples_n, max_new=max_new, temperature=temperature, seed=seed + i)[0]
            records.append(score_prompt_completions(prompts[i], comps, max_new=max_new))
            if (i + 1) % 10 == 0 or i + 1 == len(prompts):
                gen_path.write_text(json.dumps(records))
                print("Generated", i + 1, "of", len(prompts), "| kept",
                      sum(1 for r in records if r.get("kept")), flush=True)
        gen_path.write_text(json.dumps(records))
        # Strip bulky completion lists in the summary file, keep one example each.
        yield_stats = yield_report(records)
        (out / "rft-yield.json").write_text(json.dumps({
            "yield": yield_stats,
            "n_prompts": len(prompts),
            "samples_per_prompt": samples_n,
            "max_new_tokens": max_new,
            "temperature": temperature,
            "gsm8k": gsm_meta,
            "by_source_examples": {
                source: next(({"prompt": r["prompt"], "kept": r.get("kept"), "answer": r.get("answer")}
                              for r in records if r.get("source") == source and r.get("kept")), None)
                for source in sorted({r.get("source") for r in records})
            },
        }, indent=2))
        print("RFT yield:", json.dumps(yield_stats, indent=2), flush=True)
        kept_pairs = [(r["prompt"], r["kept"]) for r in records if r.get("kept")]

    report = {"parent_locked_eval": parent_eval["summary"], "rft_yield": yield_stats,
              "stage": stage, "rft_mode": rft_mode}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    train_after = (stage == "rft-baseline") or (stage == "rft" and rft_train)
    if not train_after:
        metrics = {
            "additional_steps": 0, "candidate_uploadable": False, "rft_train": False,
            "stage": stage, "rft_mode": rft_mode, "run_name": out.name, "step": int(pm.get("step") or 0),
            "parent_revision": revision, "parent_weights_sha256": pm["weights_sha256"],
            "parent_reported_train_tokens": pm.get("train_tokens"), "parameters": params,
            "config_sha256": config_hash(cfg), "training_track": "rejection-sampling-pilot",
            "dataset": recipe, "device": device, "model_size": model_size,
            "target_repo": target_repo_id, "target_revision": target_revision,
            "locked_eval_sha256": eval_set["sha256"],
            "parent_locked_eval": parent_eval["summary"], "rft_yield": yield_stats,
            "seed": seed, "learning_rate": lr, "batch_size": batch_size, "grad_accum": grad_accum,
            "prompt_format": "User: {prompt}\\nAssistant:",
            "evaluation_sha256": sha256(out / "evaluation.json"),
            "data_provenance_sha256": None,
            "note": "Yield-only RFT pilot. No new candidate weights were written. Chat-0.2 was not modified.",
        }
        provenance = {"stage": stage, "rft_mode": rft_mode, "locked_eval_sha256": eval_set["sha256"],
                      "rft_yield": yield_stats, "gsm8k": gsm_meta,
                      "parent_revision": revision, "requested_parent_revision": requested_rev}
        (out / "data-provenance.json").write_text(json.dumps(provenance, indent=2))
        metrics["data_provenance_sha256"] = sha256(out / "data-provenance.json")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False))
        print("COMPLETED yield-only pilot:", out, "| kept",
              None if not yield_stats else "%s/%s" % (yield_stats["kept"], yield_stats["total"]), flush=True)
        return metrics

    if stage == "rft":
        if len(kept_pairs) < 32:
            raise RuntimeError(
                "RFT kept only %s responses, which is too few to train (need at least 32). "
                "Inspect rft-yield.json and do not start a full run yet." % len(kept_pairs))
        replay_pairs = []
        if needs_jaron(recipe, stage=stage, rft_train=True):
            if not jaron_path:
                print("No Jaron file; training on kept RFT pairs only.", flush=True)
            else:
                t, v, sources, meta = prepare(recipe, repo_dir, tok, cfg.context, eot, seed, jaron_path)
                # Recover original text pairs from the encoded set is hard; reload via prepare_instruct
                # mix is already encoded. Replay by decoding is not available, so mix at the tensor
                # level below after encoding kept pairs.
                replay_ds = t
        else:
            replay_ds = None
            meta = {"recipe": recipe}
        train_ds = encode_pairs(kept_pairs, tok, cfg.context, eot)
        if replay_ds is not None and REPLAY_FRACTION > 0:
            import torch as _torch
            from torch.utils.data import TensorDataset
            n_keep = len(train_ds)
            n_replay = min(len(replay_ds), max(1, int(round(n_keep * REPLAY_FRACTION / (1 - REPLAY_FRACTION)))))
            idx = _torch.randperm(len(replay_ds), generator=_torch.Generator().manual_seed(seed))[:n_replay]
            rx, ry = replay_ds.tensors[0][idx], replay_ds.tensors[1][idx]
            train_ds = TensorDataset(_torch.cat([train_ds.tensors[0], rx], 0),
                                     _torch.cat([train_ds.tensors[1], ry], 0))
            meta = {"recipe": recipe, "kept": n_keep, "replay": int(n_replay),
                    "replay_fraction_target": REPLAY_FRACTION, "sft": meta}
        else:
            meta = {"recipe": recipe, "kept": len(train_ds), "replay": 0}
        val_pairs = [(item["prompt"], item["answer"]) for item in eval_set["items"]
                     if item.get("task") == "exact-number" and item.get("answer")]
        val_ds = encode_pairs(val_pairs, tok, cfg.context, eot)
        provenance = {"stage": stage, "rft_mode": rft_mode, "locked_eval_sha256": eval_set["sha256"],
                      "rft_yield": yield_stats, "train": meta, "parent_revision": revision,
                      "requested_parent_revision": requested_rev, "loss": "assistant tokens only"}
    else:
        if needs_jaron(recipe, stage=stage) and not jaron_path:
            raise ValueError("The SFT baseline requires the original Jaron JSON.")
        train_ds, val_ds, sources, meta = prepare(recipe, repo_dir, tok, cfg.context, eot, seed, jaron_path)
        provenance = {"stage": stage, "recipe": recipe, "locked_eval_sha256": eval_set["sha256"],
                      "sft": meta, "parent_revision": revision, "requested_parent_revision": requested_rev,
                      "note": "SFT baseline: original instruction data, same steps and learning rate as RFT."}

    (out / "data-provenance.json").write_text(json.dumps(provenance, indent=2))
    save_corpus(out / "processed-corpus.npz", train_ds, val_ds, revision)

    collate = collate_instruction
    train = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=collate,
                       generator=torch.Generator().manual_seed(seed))
    val = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    if not len(train):
        raise RuntimeError("Too few training examples for this RFT or baseline run.")
    latest = {}

    def checkpoint(step, inputs, targets, updates, loss, elapsed):
        partial = out / "partial.safetensors"
        tmp = out / "partial.tmp"
        digest = save_weights(tmp, model.state_dict(), model.state_dict())
        tmp.replace(partial)
        latest.update({"additional_steps": step, "train_tokens": inputs, "supervised_target_tokens": targets,
                       "optimizer_updates": updates, "last_train_loss": loss, "elapsed_seconds": elapsed,
                       "weights_sha256": digest})
        (out / "partial.json").write_text(json.dumps(latest, indent=2))
        print("Saved step", step, "to", out, flush=True)

    report_train = train_model(model, train, val, {}, device, steps, grad_accum, lr, seed, checkpoint,
                               lambda: generate_samples(model, tok, cfg.context, eot, device),
                               start_step=0, optimizer_file=str(out / "partial-optimizer.pt"))
    candidate_eval = evaluate_locked(model, tok, cfg.context, eot, device, eval_set=eval_set,
                                     repo_dir=repo_dir, max_new=max_new)
    (out / "locked-eval-candidate.json").write_text(json.dumps(candidate_eval, indent=2, allow_nan=False))
    report = {"parent_locked_eval": parent_eval["summary"], "candidate_locked_eval": candidate_eval["summary"],
              "rft_yield": yield_stats, "stage": stage, "rft_mode": rft_mode,
              "parent_val_loss": report_train["parent_val_loss"],
              "candidate_val_loss": report_train["candidate_val_loss"],
              "parent_samples": report_train.get("parent_samples"),
              "candidate_samples": report_train.get("candidate_samples")}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "partial.safetensors").replace(out / ("step-%06d.safetensors" % steps))
    metrics = {**latest, "candidate_uploadable": True, "rft_train": True, "stage": stage,
               "rft_mode": rft_mode, "run_name": out.name, "step": int(pm.get("step") or 0) + steps,
               "step_scope": "attempted optimizer steps; see optimizer_updates",
               "parent_revision": revision, "parent_weights_sha256": pm["weights_sha256"],
               "parent_reported_train_tokens": pm.get("train_tokens"), "parameters": params,
               "config_sha256": config_hash(cfg),
               "training_track": "rejection-sampling" if stage == "rft" else "sft-baseline",
               "dataset": recipe, "device": device, "model_size": model_size,
               "target_repo": target_repo_id, "target_revision": target_revision,
               "validation_loss_scope": "response targets only",
               "val_loss": report_train["candidate_val_loss"],
               "parent_val_loss_same_windows": report_train["parent_val_loss"],
               "locked_eval_sha256": eval_set["sha256"],
               "parent_locked_eval": parent_eval["summary"],
               "candidate_locked_eval": candidate_eval["summary"],
               "rft_yield": yield_stats, "train_examples": len(train_ds),
               "validation_examples": len(val_ds), "seed": seed, "learning_rate": lr,
               "batch_size": batch_size, "grad_accum": grad_accum,
               "prompt_format": "User: {prompt}\\nAssistant:",
               "data_provenance_sha256": sha256(out / "data-provenance.json"),
               "evaluation_sha256": sha256(out / "evaluation.json")}
    if (out / "partial.json").is_file():
        (out / "partial.json").unlink()
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps({"parent_locked_eval": parent_eval["summary"],
                      "candidate_locked_eval": candidate_eval["summary"],
                      "rft_yield": yield_stats}, indent=2), flush=True)
    print("COMPLETED:", out, "| stage", stage, "| step", metrics["step"], flush=True)
    print("Chat-0.2 parent was not modified. Review the new Hugging Face PR before merging.", flush=True)
    return metrics
