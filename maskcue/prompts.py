_DEFAULT_CAMO_LABELS_CORE = [
    # ---- 人类 ----
    "man",
    "woman",
    "child",
    "boy",
    "girl",
    "soldier",
    # ---- 泛类 ----
    "mammal",
    "reptile",
    "amphibian",
    "bird",
    "fish",
    "insect",
    "arthropod",
    # ---- 两栖类 ----
    "frog",
    "toad",
    "salamander",
    "newt",
    # ---- 陆地动物 ----
    "ant",
    "bug",
    "cat",
    "caterpillar",
    "centipede",
    "chameleon",
    "cheetah",
    "deer",
    "dog",
    "duck",
    "gecko",
    "giraffe",
    "grouse",
    "kangaroo",
    "leopard",
    "lion",
    "lizard",
    "monkey",
    "rabbit",
    "raccoon",
    "sheep",
    "snake",
    "spider",
    "stick insect",
    "tiger",
    "wolf",
    # ---- 水生动物 ----
    "frogfish",
    "ghost pipefish",
    "leafy sea dragon",
    "octopus",
    "hermit crab",
    "pipefish",
    "scorpionfish",
    "seahorse",
    "shrimp",
    "slug",
    "starfish",
    "stingaree",
    "stingray",
    "turtle",
    "tortoise",
    # ---- 飞行动物 ----
    "bat",
    "bee",
    "beetle",
    "bittern",
    "butterfly",
    "cicada",
    "dragonfly",
    "frogmouth",
    "grasshopper",
    "heron",
    "katydid",
    "mantis",
    "mockingbird",
    "moth",
    "owl",
    "owlfly",
    # ---- 其他动物 ----
    "worm",
    "batfish",
    "clownfish",
    "crab",
    "crocodile",
    "crocodile fish",
    "flounder",
    # ---- 补充类别 ----
    "iguana",
    "viper",
    "python",
    "alligator",
    "hawk",
    "eagle",
    "goose",
    "crane",
    "sparrow",
    "parrot",
    "crow",
    "magpie",
    "pigeon",
    "peacock",
    "pheasant",
    "fox",
    "wildcat",
    "bear",
    "elk",
    "moose",
    "hare",
    "squirrel",
    "rat",
    "mouse",
    "scorpion",
    "wasp",
    "lobster",
    "squid",
]


_GENERIC_FALLBACKS = ["animal", "person", "camouflaged animal", "camouflaged object"]


_GENERIC_RESCUE_FALLBACKS = [
    "camouflaged animal",
    "camouflaged object",
    "hidden animal",
    "hidden object",
    "animal in background",
]


def split_specific_and_generic_labels(labels):
    generic_alias = {"animal", "person", "human", "object", "creature"}
    specific = []
    generic = []

    for label in labels:
        if label in generic_alias:
            generic.append("person" if label == "human" else label)
        else:
            specific.append(label)

    if not specific:
        specific = labels.copy()

    if not generic:
        generic = _GENERIC_FALLBACKS.copy()

    # 去重并保持顺序
    generic = list(dict.fromkeys(generic))
    specific = list(dict.fromkeys(specific))
    return specific, generic


def _build_prompt_variants(label: str):
    base = label.strip().lower()
    variants = [base]
    if not base.startswith("camouflaged"):
        variants.append(f"camouflaged {base}")
    if not base.startswith("hidden"):
        variants.append(f"hidden {base}")
    return list(dict.fromkeys([x for x in variants if len(x) > 0]))
