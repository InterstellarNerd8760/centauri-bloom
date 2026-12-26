"""Pick GoodWiki (Wikipedia Good + Featured) articles that build understanding.

Rule: keep an article only if some category matches KEEP and none matches DROP.
DROP wins, so a footballer who studied physics is still dropped.
"""
import re

DROP = re.compile(r"\b(" + "|".join([
    r"films?", r"video games?", r"games", r"songs?", r"albums?", r"singles", r"television", r"tv",
    r"episodes?", r"sitcoms?", r"soap operas?", r"anime", r"manga", r"comics?", r"cartoons?",
    r"animated", r"fictional", r"characters?", r"musicals?", r"music videos?", r"bands?",
    r"musicians?", r"singers?", r"rappers?", r"record labels?", r"concert tours?", r"actors?",
    r"actresses", r"comedians?", r"comedy", r"celebrit\w*", r"pornograph\w*", r"wrestl\w*",
    r"football\w*", r"soccer", r"baseball", r"basketball", r"cricket\w*", r"rugby", r"hockey",
    r"tennis", r"golf\w*", r"boxing", r"boxers", r"olympi\w*", r"racing", r"racecourses?",
    r"nascar", r"formula one", r"sports?", r"sportspeople", r"athletes?", r"players", r"league",
    r"seasons?", r"cup", r"championships?", r"tournaments?", r"stadiums?", r"teams?",
    r"roads?", r"highways?", r"interstate", r"state routes?", r"routes?", r"bridges in",
    r"radio stations?", r"television stations?", r"beauty pageants?", r"reality",
    r"youtubers?", r"internet memes?", r"star wars", r"star trek", r"doctor who", r"the simpsons",
    r"pok[eé]mon", r"mario", r"zelda", r"final fantasy", r"marvel", r"dc comics", r"batman",
    r"superman", r"harry potter", r"disney", r"nintendo", r"playstation", r"xbox",
]) + r")\b", re.I)

KEEP = re.compile(r"\b(" + "|".join([
    r"science\w*", r"scientists?", r"mathemat\w*", r"physic\w*", r"chemi\w*", r"biolog\w*",
    r"species", r"genera", r"genus", r"taxa", r"animals?", r"mammals?", r"birds?", r"reptiles?",
    r"amphibians?", r"fish", r"insects?", r"plants?", r"flora", r"fauna", r"fungi", r"bacteria",
    r"viruses?", r"dinosaurs?", r"fossils?", r"paleontology", r"evolution", r"ecology",
    r"astronom\w*", r"planets?", r"moons?", r"stars", r"galax\w*", r"solar system", r"space",
    r"geolog\w*", r"minerals?", r"volcano\w*", r"earthquakes?", r"meteorolog\w*", r"climate",
    r"weather", r"tropical cyclones?", r"oceans?", r"rivers?", r"lakes?", r"mountains?",
    r"islands?", r"geography", r"countries", r"medicine", r"medical", r"diseases?", r"anatomy",
    r"health", r"neuroscience", r"psycholog\w*", r"economics?", r"economists?", r"philosoph\w*",
    r"logic", r"linguistics?", r"languages?", r"grammar", r"writing systems?", r"alphabets?",
    r"history", r"historians?", r"ancient", r"medieval", r"empires?", r"dynast\w*",
    r"civili[sz]ations?", r"archaeolog\w*", r"revolutions?", r"religio\w*", r"mytholog\w*",
    r"technology", r"engineering", r"inventions?", r"computing", r"computer science",
    r"inventors?", r"chemical elements?", r"education", r"law", r"governments?", r"constitutions?",
    r"agricultur\w*", r"food", r"architecture", r"literature", r"poets?", r"novelists?",
]) + r")\b", re.I)


def keep_article(categories, title=""):
    cats = [c for c in (categories or []) if isinstance(c, str)]
    if not cats:
        return False
    text = " | ".join(cats)
    if DROP.search(text):
        return False
    return KEEP.search(text) is not None


def format_article(title, markdown):
    """Plain article text with the title as a heading. GoodWiki already removed
    references, files, infoboxes and tables."""
    body = (markdown or "").strip()
    return f"{title.strip()}\n\n{body}" if title else body
