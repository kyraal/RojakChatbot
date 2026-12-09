"""Small, manually annotated starter corpus for spaCy domain NER.

Expand this with independently annotated classmate/customer examples. Entity
offsets are generated from exact visible substrings to avoid hand-count errors.
"""
LABELS = ("PRODUCT", "COLOUR", "SIZE", "MATERIAL", "PLATFORM")

TRAIN_TEXTS = [
    ("Is Baju Melayu available in Royal Blue?", [("Baju Melayu", "PRODUCT"), ("Royal Blue", "COLOUR")]),
    ("Saya beli Baju Kurung warna maroon dekat Shopee.", [("Baju Kurung", "PRODUCT"), ("maroon", "COLOUR"), ("Shopee", "PLATFORM")]),
    ("Does size M fit this kurta?", [("size M", "SIZE"), ("kurta", "PRODUCT")]),
    ("Saiz L untuk baju melayu ni okay tak?", [("Saiz L", "SIZE"), ("baju melayu", "PRODUCT")]),
    ("The material is cotton and soft.", [("cotton", "MATERIAL")]),
    ("Kain satin ni panas tak?", [("satin", "MATERIAL")]),
    ("Warna dusty green sama macam gambar?", [("dusty green", "COLOUR")]),
    ("I ordered the Baju Kurung from Lazada.", [("Baju Kurung", "PRODUCT"), ("Lazada", "PLATFORM")]),
    ("Baju ni ada colour hitam?", [("Baju", "PRODUCT"), ("hitam", "COLOUR")]),
    ("Can I get size XL in blue?", [("size XL", "SIZE"), ("blue", "COLOUR")]),
    ("Material chiffon nampak cantik.", [("chiffon", "MATERIAL")]),
    ("Kurta warna crimson red tu lawa.", [("Kurta", "PRODUCT"), ("crimson red", "COLOUR")]),
    ("Saiz S atau M lebih sesuai?", [("Saiz S", "SIZE"), ("M", "SIZE")]),
    ("Cotton fabric ni breathable ke?", [("Cotton fabric", "MATERIAL")]),
    ("Baju Melayu warna putih untuk raya.", [("Baju Melayu", "PRODUCT"), ("putih", "COLOUR")]),
    ("I saw this outfit on TikTok Shop.", [("TikTok Shop", "PLATFORM")]),
    ("Size 2 untuk baju baby.", [("Size 2", "SIZE"), ("baju", "PRODUCT")]),
    ("Kain polyester ni mudah iron?", [("polyester", "MATERIAL")]),
    ("Deep burgundy nampak darker in person.", [("Deep burgundy", "COLOUR")]),
    ("Baju kurung modern ni ada saiz XS?", [("Baju kurung", "PRODUCT"), ("saiz XS", "SIZE")]),
    ("Is the silk material comfortable?", [("silk", "MATERIAL")]),
    ("Warna biru dia macam navy.", [("biru", "COLOUR"), ("navy", "COLOUR")]),
    ("I bought a kurta in size L from Shopee.", [("kurta", "PRODUCT"), ("size L", "SIZE"), ("Shopee", "PLATFORM")]),
    ("Kain linen sesuai untuk cuaca panas?", [("linen", "MATERIAL")]),
    ("Baju ni warna pink atau nude cream?", [("Baju", "PRODUCT"), ("pink", "COLOUR"), ("nude cream", "COLOUR")]),
    ("Saiz 4 untuk seluar anak.", [("Saiz 4", "SIZE"), ("seluar", "PRODUCT")]),
    ("The Baju Melayu is made from cotton.", [("Baju Melayu", "PRODUCT"), ("cotton", "MATERIAL")]),
    ("Saya jumpa dekat Shopee, warna hijau.", [("Shopee", "PLATFORM"), ("hijau", "COLOUR")]),
    ("Does size S run small?", [("size S", "SIZE")]),
    ("Material crepe nampak flowy.", [("crepe", "MATERIAL")]),
    ("Kurta warna kelabu ni cantik.", [("Kurta", "PRODUCT"), ("kelabu", "COLOUR")]),
    ("Order baju warna gold dekat Lazada.", [("baju", "PRODUCT"), ("gold", "COLOUR"), ("Lazada", "PLATFORM")]),
    ("Saiz XL ada untuk Baju Kurung?", [("Saiz XL", "SIZE"), ("Baju Kurung", "PRODUCT")]),
    ("This cotton blend feels lightweight.", [("cotton blend", "MATERIAL")]),
    ("Baju Melayu navy blue tu masih ada?", [("Baju Melayu", "PRODUCT"), ("navy blue", "COLOUR")]),
    ("I purchased the outfit on Shopee Malaysia.", [("outfit", "PRODUCT"), ("Shopee", "PLATFORM")]),
    ("Kain kapas untuk Baju Kurung warna biru.", [("kapas", "MATERIAL"), ("Baju Kurung", "PRODUCT"), ("biru", "COLOUR")]),
    ("Saiz 8 untuk baju kanak-kanak ada?", [("Saiz 8", "SIZE"), ("baju", "PRODUCT")]),
    ("Baju kurung moden in dusty pink, size S.", [("Baju kurung moden", "PRODUCT"), ("dusty pink", "COLOUR"), ("size S", "SIZE")]),
    ("Cotton satin material ni sesuai untuk kurta?", [("Cotton satin", "MATERIAL"), ("kurta", "PRODUCT")]),
    ("Saya order dekat TikTok Shop, warna emas.", [("TikTok Shop", "PLATFORM"), ("emas", "COLOUR")]),
    ("Is the baju kurung available in size 7?", [("baju kurung", "PRODUCT"), ("size 7", "SIZE")]),
    ("Kain kapas ni lembut ke?", [("kapas", "MATERIAL")]),
    ("Kain sutera ni lembut.", [("sutera", "MATERIAL")]),
    ("Baju kurung warna ungu dan putih.", [("Baju kurung", "PRODUCT"), ("ungu", "COLOUR"), ("putih", "COLOUR")]),
    ("Size XXL untuk kurta lelaki.", [("Size XXL", "SIZE"), ("kurta", "PRODUCT")]),
    ("Warna merah jambu nampak soft.", [("merah jambu", "COLOUR")]),
    ("The polyester fabric feels thick.", [("polyester", "MATERIAL")]),
    ("Saya order baju dekat TikTok Shop.", [("baju", "PRODUCT"), ("TikTok Shop", "PLATFORM")]),
    ("Saiz M baju ni ngam dengan badan.", [("Saiz M", "SIZE"), ("baju", "PRODUCT")]),
    ("Baju Melayu warna coklat gelap.", [("Baju Melayu", "PRODUCT"), ("coklat", "COLOUR")]),
    ("Is this satin kurta available in black?", [("satin", "MATERIAL"), ("kurta", "PRODUCT"), ("black", "COLOUR")]),
    ("Size 5 baju kanak-kanak.", [("Size 5", "SIZE"), ("baju", "PRODUCT")]),
]

DEV_TEXTS = [
    ("Baju Kurung in dusty green, size M.", [("Baju Kurung", "PRODUCT"), ("dusty green", "COLOUR"), ("size M", "SIZE")]),
    ("Kain cotton ni selesa ke?", [("cotton", "MATERIAL")]),
    ("I ordered a kurta from Shopee.", [("kurta", "PRODUCT"), ("Shopee", "PLATFORM")]),
    ("Saiz S untuk baju ni okay?", [("Saiz S", "SIZE"), ("baju", "PRODUCT")]),
    ("Warna crimson red cantik.", [("crimson red", "COLOUR")]),
    ("Does the linen material shrink?", [("linen", "MATERIAL")]),
    ("Baju Melayu warna hitam, size L.", [("Baju Melayu", "PRODUCT"), ("hitam", "COLOUR"), ("size L", "SIZE")]),
    ("Order from TikTok Shop, material satin.", [("TikTok Shop", "PLATFORM"), ("satin", "MATERIAL")]),
    ("Kurta warna maroon untuk size XL.", [("Kurta", "PRODUCT"), ("maroon", "COLOUR"), ("size XL", "SIZE")]),
    ("Saya beli seluar dekat Lazada.", [("seluar", "PRODUCT"), ("Lazada", "PLATFORM")]),
    ("Baju kurung moden warna dusty pink.", [("Baju kurung moden", "PRODUCT"), ("dusty pink", "COLOUR")]),
    ("Kain kapas untuk saiz XL.", [("kapas", "MATERIAL"), ("saiz XL", "SIZE")]),
]

TEST_TEXTS = [
    ("Is the Royal Blue Baju Melayu available in size M?", [("Royal Blue", "COLOUR"), ("Baju Melayu", "PRODUCT"), ("size M", "SIZE")]),
    ("Kain satin ni sesuai untuk baju kurung?", [("satin", "MATERIAL"), ("baju kurung", "PRODUCT")]),
    ("Saya beli kurta warna hitam dekat Shopee.", [("kurta", "PRODUCT"), ("hitam", "COLOUR"), ("Shopee", "PLATFORM")]),
    ("Does size XL fit the Baju Melayu?", [("size XL", "SIZE"), ("Baju Melayu", "PRODUCT")]),
    ("Warna maroon and material cotton.", [("maroon", "COLOUR"), ("cotton", "MATERIAL")]),
    ("Order seluar from Lazada.", [("seluar", "PRODUCT"), ("Lazada", "PLATFORM")]),
    ("Baju kurung warna hijau saiz S.", [("Baju kurung", "PRODUCT"), ("hijau", "COLOUR"), ("saiz S", "SIZE")]),
    ("Is the chiffon kurta colour purple?", [("chiffon", "MATERIAL"), ("kurta", "PRODUCT"), ("purple", "COLOUR")]),
    ("Baju Melayu warna gold, size 3.", [("Baju Melayu", "PRODUCT"), ("gold", "COLOUR"), ("size 3", "SIZE")]),
    ("Kain polyester from TikTok Shop.", [("polyester", "MATERIAL"), ("TikTok Shop", "PLATFORM")]),
    ("Saiz 8 untuk Baju Kurung.", [("Saiz 8", "SIZE"), ("Baju Kurung", "PRODUCT")]),
    ("Cotton satin kurta in dusty pink.", [("Cotton satin", "MATERIAL"), ("kurta", "PRODUCT"), ("dusty pink", "COLOUR")]),
]

# Negative examples teach the statistical model that ordinary conversation,
# questions and complaints do not automatically contain named entities.
TRAIN_TEXTS.extend([
    ("Who are you?", []),
    ("How are you?", []),
    ("Can you help me?", []),
    ("What can you do?", []),
    ("I need help with my order.", []),
    ("Not happy with the stitching.", []),
    ("Kain ni kurang selesa.", []),
    ("I want to know the price.", []),
    ("How much is this?", []),
    ("Where is my parcel?", []),
    ("Is this available?", []),
    ("Thank you for your help.", []),
    ("Good morning, I have a question.", []),
    ("The item arrived yesterday.", []),
    ("I am looking for a gift.", []),
    ("Please explain the return policy.", []),
    ("Can I speak to customer service?", []),
    ("This is not what I ordered.", []),
    ("I like this design.", []),
    ("Bye, thank you.", []),
])
DEV_TEXTS.extend([
    ("Who are you?", []),
    ("Can you help me with my order?", []),
    ("Not happy with the stitching.", []),
    ("Kain ni kurang selesa.", []),
])
TEST_TEXTS.extend([
    ("Who are you?", []),
    ("How are you?", []),
    ("Can you help me?", []),
    ("I want to know the price.", []),
])

def convert(rows):
    result = []
    for text, spans in rows:
        entities = []
        for phrase, label in spans:
            start = text.lower().find(phrase.lower())
            if start < 0:
                raise ValueError(f"Annotation {phrase!r} not found in {text!r}")
            entities.append((start, start + len(phrase), label))
        result.append((text, {"entities": entities}))
    return result
