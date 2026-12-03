"""Public calibration texts, batched anchor probes (for Procrustes alignment), and eval probes."""

CALIBRATION_TEXTS = [
    "Photosynthesis converts sunlight into chemical energy inside plant cells.",
    "The Pacific Ocean is the largest and deepest oceanic division on Earth.",
    "In classical mechanics, momentum is the product of mass and velocity.",
    "Water boils at one hundred degrees Celsius under standard atmospheric pressure.",
    "Many migratory birds navigate using Earth's magnetic field and celestial cues.",
    "The printing press dramatically accelerated the spread of scientific knowledge.",
    "Electric currents generate magnetic fields as described by Ampere's law.",
    "Coral reefs support an extraordinary diversity of marine organisms.",
    "Algorithms sort lists efficiently by dividing problems into smaller subproblems.",
    "Tectonic plates shift slowly across the Earth's mantle over millions of years.",
    "Symphonies typically consist of four distinct movements contrasting in tempo.",
    "Antibiotics target bacterial structures without harming most human cells.",
    "Glass is formed by cooling molten silica rapidly before crystals can grow.",
    "Prime numbers greater than two are always odd integers.",
    "Glaciers carve deep valleys as they advance and retreat over mountain ranges.",
    "Solar eclipses occur when the Moon passes directly between Earth and the Sun.",
    "Volcanic eruptions release magma, ash, and gases from beneath Earth's crust.",
    "DNA molecules store genetic instructions in sequences of four nucleotide bases.",
    "Suspension bridges distribute weight across thick steel cables anchored in towers.",
    "Atmospheric pressure decreases exponentially with increasing altitude above sea level.",
    "Fermentation allows yeast cells to produce energy in the absence of oxygen.",
    "Seismographs detect and record vibrations traveling through planetary interiors.",
    "Catalysts speed up chemical reactions without being consumed in the process.",
    "Magnetite crystals align naturally with surrounding geomagnetic fields when cooling.",
]

BASE_ANCHOR_PROBES = [
    "The capital city of France is", "The capital city of Japan is",
    "The capital city of Brazil is", "The capital city of Egypt is",
    "The capital city of Canada is", "The capital city of Italy is",
    "The capital city of India is", "The capital city of Spain is",
    "The capital city of Norway is", "The capital city of Greece is",
    "The capital city of Mexico is", "The capital city of Poland is",
    "The capital city of Germany is", "The capital city of China is",
    "The capital city of Sweden is", "The capital city of Turkey is",
    "The chemical symbol for hydrogen is", "The chemical symbol for oxygen is",
    "The chemical symbol for carbon is", "The chemical symbol for iron is",
    "The chemical symbol for gold is", "The chemical symbol for silver is",
    "The SI unit of force is", "The SI unit of energy is",
    "The planet closest to the Sun is", "The largest planet in our solar system is",
    "The organ that pumps blood through the body is", "The largest organ of the human body is",
    "The opposite of hot is", "The opposite of bright is",
    "The opposite of loud is", "The opposite of fast is",
    "The opposite of heavy is", "The opposite of ancient is",
    "The color of a clear daytime sky is", "The color of fresh green grass is",
    "The color of ripe lemons is", "The color of freshly fallen snow is",
    "A polygon with three straight sides is called a", "The only even prime number is",
]

# 350+ diverse everyday, scientific, and relational concept words (disjoint from test entities)
CONCEPT_WORDS = [
    "ocean", "mountain", "river", "forest", "desert", "glacier", "volcano", "island",
    "valley", "canyon", "meadow", "jungle", "tundra", "prairie", "harbor", "lagoon",
    "planet", "galaxy", "comet", "nebula", "asteroid", "eclipse", "gravity", "orbit",
    "proton", "neutron", "electron", "photon", "molecule", "crystal", "isotope", "plasma",
    "voltage", "current", "magnet", "prism", "mirror", "laser", "radar", "compass",
    "engine", "turbine", "battery", "circuit", "sensor", "antenna", "rocket", "bridge",
    "tunnel", "tower", "castle", "temple", "library", "museum", "theater", "stadium",
    "market", "bakery", "kitchen", "garden", "orchard", "vineyard", "pasture", "stable",
    "wheat", "barley", "coffee", "cocoa", "sugar", "pepper", "butter", "cheese",
    "bread", "pasta", "honey", "olive", "lemon", "apple", "cherry", "banana",
    "orange", "melon", "grape", "peach", "walnut", "almond", "ginger", "garlic",
    "tiger", "eagle", "whale", "dolphin", "falcon", "salmon", "turtle", "penguin",
    "rabbit", "badger", "otter", "beaver", "camel", "zebra", "giraffe", "leopard",
    "spider", "beetle", "hornet", "cricket", "monarch", "lobster", "oyster", "coral",
    "oak", "maple", "cedar", "willow", "bamboo", "cactus", "fern", "moss",
    "tulip", "daisy", "orchid", "lotus", "petal", "pollen", "root", "branch",
    "violin", "piano", "trumpet", "flute", "cello", "guitar", "rhythm", "melody",
    "harmony", "chorus", "sonata", "ballad", "poetry", "novel", "essay", "drama",
    "canvas", "marble", "bronze", "copper", "nickel", "zinc", "quartz", "granite",
    "basalt", "slate", "clay", "cement", "timber", "cotton", "linen", "velvet",
    "leather", "rubber", "paper", "cardboard", "bottle", "hammer", "chisel", "wrench",
    "needle", "thread", "button", "zipper", "ladder", "bucket", "shovel", "anchor",
    "rudder", "paddle", "saddle", "helmet", "jacket", "sleeve", "pocket", "collar",
    "winter", "summer", "autumn", "spring", "morning", "evening", "midnight", "sunrise",
    "thunder", "blizzard", "rainbow", "breeze", "monsoon", "drought", "flood", "frost",
    "doctor", "surgeon", "nurse", "teacher", "lawyer", "judge", "pilot", "sailor",
    "farmer", "baker", "painter", "sculptor", "chemist", "biologist", "physicist", "historian",
    "athlete", "scholar", "poet", "author", "editor", "architect", "engineer", "mechanic",
    "memory", "logic", "reason", "curiosity", "courage", "patience", "wisdom", "justice",
    "freedom", "honesty", "empathy", "gratitude", "harmony", "silence", "motion", "balance",
    "energy", "momentum", "friction", "inertia", "pressure", "density", "volume", "velocity",
    "matrix", "vector", "tensor", "scalar", "radius", "angle", "triangle", "polygon",
    "sphere", "cylinder", "pyramid", "spiral", "pattern", "sequence", "fraction", "percent",
    "network", "server", "router", "packet", "cipher", "token", "kernel", "compiler",
    "browser", "database", "storage", "backup", "search", "filter", "signal", "channel",
    "riverbank", "waterfall", "pond", "stream", "glacier", "iceberg", "snowfall", "hailstone",
    "heart", "lungs", "liver", "kidney", "muscle", "tendon", "skeleton", "nerve",
    "artery", "cell", "tissue", "enzyme", "protein", "vitamin", "glucose", "mineral",
    "vaccine", "fever", "cough", "bandage", "clinic", "pharmacy", "surgery", "therapy",
    "airport", "station", "highway", "railway", "subway", "ferry", "bicycle", "tractor",
    "clock", "calendar", "journal", "letter", "envelope", "stamp", "parcel", "invoice",
    "coin", "currency", "budget", "profit", "credit", "ledger", "factory", "warehouse",
]

ANCHOR_PROBES = list(BASE_ANCHOR_PROBES)
for w in CONCEPT_WORDS:
    ANCHOR_PROBES.append(f"The meaning of {w} is")
    ANCHOR_PROBES.append(f"In general, {w} refers to")
    ANCHOR_PROBES.append(f"A common property of {w} is")

PPL_EVAL_TEXTS = [
    "Astronomy relies on telescopes across the electromagnetic spectrum to observe distant galaxies and nebulae.",
    "During winter, shorter daylight hours trigger physiological dormancy in deciduous trees across temperate forests.",
    "Modern cryptography depends on mathematical problems that are easy to verify yet computationally hard to invert.",
    "Freshwater rivers carry dissolved minerals from continental mountains down into coastal estuaries.",
]

PREFIX_POOL = [
    "",
    "A triangle has three sides. ",
    "Water boils at one hundred degrees. ",
    "The moon orbits around the planet Earth. ",
    "Prime numbers are greater than one. ",
    "Clouds form when warm air rises. ",
]
