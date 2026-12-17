"""
Pakistan Food Composition Table (Revised 2001) - RAG chatbot
Stack: fastembed (ONNX embeddings, CPU) + FAISS (vector search) + Groq (LLM) + Flask (web UI)

How it works (simple version):
 1. The table is stored inside this file (transcribed from the scanned PDF).
 2. On startup every food / dish / table is turned into a text "chunk" and embedded.
 3. Chunks go into a FAISS index.
 4. For each question we fetch the most relevant chunks and ask Groq to answer ONLY from them.

Run locally / Colab:  python app.py            (web UI)      python app.py --cli   (terminal chat)
Render:               gunicorn app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT
Needs env var:        GROQ_API_KEY
"""
import os
import re
import sys
import threading
import time

import numpy as np
from flask import Flask, Response, jsonify, request

GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = int(os.environ.get("TOP_K", "10"))

# --------------------------------------------------------------------------------------
# 1. DATA  (values per 100 g edible portion, exactly as printed; "-" = not reported)
# --------------------------------------------------------------------------------------
PROX_FIELDS = [
    ("energy", "Energy", "kcal"), ("moisture", "Moisture", "g"), ("protein", "Protein", "g"),
    ("fat", "Fat (lipid)", "g"), ("carb", "Carbohydrate", "g"), ("fibre", "Fibre", "g"), ("ash", "Ash", "g"),
]
MIN_FIELDS = [
    ("calcium", "Calcium", "mg"), ("phosphorus", "Phosphorus", "mg"), ("iron", "Iron", "mg"),
    ("zinc", "Zinc", "mg"), ("iodine", "Iodine", "ppm"), ("thiamin", "Thiamin (B1)", "mg"),
    ("riboflavin", "Riboflavin (B2)", "mg"), ("niacin", "Niacin", "mg"), ("vitc", "Vitamin C", "mg"),
    ("bcarotene", "Beta-carotene", "mcg"), ("vita", "Vitamin A", "RE"), ("cholesterol", "Cholesterol", "mg"),
]
ALL_FIELDS = PROX_FIELDS + MIN_FIELDS

# Format: Sr|English|Urdu|Scientific|Energy kcal|Moisture|Protein|Fat|Carbohydrate|Fibre|Ash
PROX_TEXT = """
#Cereal and Cereal Products
1|Barley Whole grain flour|Jou|Hordeum Vulgare|339|12.9|9.6|2.5|72.6|5.3|3.2
2|Corn Whole grain flour|Makai|Zea Mays-L|276|13.1|9.6|3.2|70.0|1.8|1.1
3|Corn Flakes|Makai|Zea Mays-L|375|3.7|7.4|0.4|78.6|1.5|2.5
4|Corn Bread|Makai|Zea Mays-L|203|51.5|5.4|2.5|38.8|1.2|0.7
5|Millet Pearl Whole grain flour|Bajra|Pennisetum Typhoides|345|11.6|10.5|4.0|69.0|1.7|2.2
6|Oat Whole grain flour|Jei|Avena Sativa|354|10.9|12.6|5.9|63.2|9.5|2.9
7|Rye Whole grain flour|Rei|Secale Cereale|334|12.1|12.1|2.2|71.1|1.9|1.7
8|Rice Polished|Chaval|Oryza Sativa|360|12.1|6.7|0.9|79.5|0.4|0.5
9|Rice Polished Boiled|Chaval|Oryza Sativa|163|67.6|3.2|0.3|28.8|0.1|0.2
10|Rice Polished Fried|Chaval|Oryza Sativa|268|52.3|4.4|12.4|33.7|0.6|0.9
11|Rice Flakes|Chaval|Oryza Sativa|346|12.2|6.6|1.2|77.2|0.7|2.0
12|Sorghum whole grain flour|Cheri|Sorghum vulgare|341|11.4|10.2|3.9|72.2|2.0|1.8
13|Sorghum Bread|Cheri|Sorghum vulgare|267|29.0|5.3|3.4|56.8|3.4|2.0
14|Vermicelli|Savian|Sorghum vulgare|345|12.6|9.6|0.6|74.6|0.2|0.7
15|Wheat Whole grain flour|Atta|Triticum aestivum|357|12.7|10.0|1.2|75.1|1.0|0.9
16|Wheat flour refined|Maida|Triticum aestivum|350|12.7|10.8|1.4|75.8|0.8|0.9
17|Wheat flour granular|Suji|Triticum aestivum|370|9.5|10.2|2.0|77.3|0.5|0.5
18|Wheat Bread (Nan)|Nan|Triticum aestivum|369|10.9|10.3|1.7|75.5|1.0|1.1
19|Wheat Bread (Chapati)|Chapati|Triticum aestivum|259|30.9|8.8|1.2|57.0|0.8|1.6
20|Wheat Bread (Parata)|Parata|Triticum aestivum|364|27.4|8.6|21.4|39.8|1.9|1.8
21|Wheat Bread (Puri)|Puri|Triticum aestivum|293|37.2|8.6|9.1|44.3|0.0|0.8
22|Wheat Bread (Double Roti)|Double Roti|Triticum aestivum|263|35.4|8.4|1.3|54.8|1.5|1.3
23|Wheat Flour Biscuit|Biscuit|Triticum aestivum|440|9.2|9.1|7.2|73.7|0.5|0.7
#Legumes
24|Broad Bean Raw|Lobia|Vicia Faba|341|11.9|25.8|1.4|53.2|5.8|3.1
25|Broad Bean Cooked|Lobia|Vicia Faba|175|58.5|14.2|1.2|20.9|2.7|2.5
26|Chickpea Raw|Channa|Cicer arietinum|360|9.8|20.5|3.8|60.7|3.9|2.9
27|Chickpea Cooked|Channa|Cicer arietinum|187|51.9|12.4|3.8|28.8|3.7|1.3
28|Cow Pea Raw|Rawan|Vigna unguiculata|346|9.5|22.1|1.4|62.2|4.2|3.2
29|Cow Pea Cooked|Rawan|Vigna unguiculata|116|67.3|9.5|0.9|20.3|1.6|1.1
30|Kidney Bean Raw|Moth|Phaseolus vulgaris|339|10.4|22.0|1.6|59.6|4.5|3.5
31|Kidney Bean Cooked|Moth|Phaseolus vulgaris|154|59.2|11.4|1.0|25.7|1.9|1.8
32|Lentil raw|Masur|Lens culinaris|348|10.0|24.8|1.1|59.7|3.6|3.0
33|Lentil cooked|Masur|Lens culinaris|178|68.3|11.2|1.4|16.6|2.0|2.0
34|Mung Bean raw|Mung|Vigna Radiata|337|6.8|22.5|1.4|63.8|3.5|3.4
35|Mung Bean cooked|Mung|Vigna Radiata|120|66.5|9.2|0.7|23.4|1.0|1.4
36|Mash Bean Raw|Mash|Phaseolus Radiatus|363|7.5|23.4|1.5|62.2|2.2|3.2
37|Mash Bean Cooked|Mash|Phaseolus Radiatus|158|62.5|10.6|1.0|22.5|1.7|1.7
38|Pigeon Pea Raw|Arhar|Cajanus cajan|345|9.7|21.0|1.6|64.6|1.3|3.6
39|Pigeon Pea Cooked|Arhar|Cajanus cajan|135|70.2|8.8|0.8|17.1|1.9|1.2
40|Pea Garden Raw|Matter|Pisum Sativum|336|12.0|23.1|1.2|58.2|4.8|2.2
41|Pea Garden Cooked|Matter|Pisum Sativum|84|73.7|8.8|0.6|15.5|0.5|0.9
42|Soybean Seed||Glycine Max-L|411|9.5|36.0|18.3|28.9|4.3|4.8
43|Sunflower Seed||Helianthus annus|236|6.3|24.1|28.5|33.3|5.4|2.4
#Vegetables
44|Bath Sponge|Tori|Luffa segyptice|18|94.0|1.0|0.2|4.0|0.7|0.4
45|Bottle Gourd|Kaddu|Legenaria vulgaris|15|94.8|1.1|0.2|3.6|0.7|0.5
46|Bitter Gourd|Karela|Momordica charentia|19|93.0|1.1|0.2|4.4|1.1|0.7
47|Bringal (Brinjal, Eggplant)|Baingan|Solanum melongena|26|88.7|1.2|0.3|5.8|0.7|0.4
48|Cauliflower|Phool Gobhi|Brassica oleracea botrytis|27|92.7|1.8|0.2|4.8|0.7|0.6
49|Cucumber|Khira|Cucumis sativus|16|95.1|0.8|0.1|3.2|0.5|0.5
50|Cabbage|Band Gobhi|Bressica oleracea capitata|23|92.0|1.5|0.2|4.8|0.9|0.6
51|Kulfa|Sag kulfa|Portulaca Oleracea|23|92.0|1.7|0.3|3.4|0.7|1.5
52|Lady Finger (Okra)|Bhindi|Hibiscus esculentus|35|88.4|2.1|0.2|7.9|1.1|1.0
53|Lettuce|Salad|Lactuca sativum|18|94.1|1.3|0.2|3.1|0.6|0.8
54|Mountain ebony|Kutchnar|Bauhinia variegata|56|82.1|2.2|0.5|13.0|1.3|1.1
55|Mustard leaves|Sag Sarson|Brassica compestris var Sarson|55|86.8|3.7|0.4|7.3|1.1|1.2
56|Moongra|Mongra|Raphus sativus|25|90.5|2.0|0.2|4.6|0.6|1.0
57|Mint Leaves|Podina|Mentha viridis|38|87.3|3.2|0.6|6.6|1.5|1.8
58|Mushroom|Khumbi|Agaricus campestris|16|91.7|2.8|0.2|3.3|0.8|0.8
59|Pepper Sweet|Mirch|Capsicum annum|25|92.3|1.3|0.3|4.8|1.3|0.6
60|Pepper Hot|Mirch suruk|Capsicum frutescens|35|89.3|1.8|0.3|9.3|2.1|0.6
61|Pumpkin|Halva Kaddu|cucrubita maxima|44|86.8|1.2|0.2|10.3|0.9|0.8
62|Spinach|Palak|Spinacia oleracea|27|92.7|2.1|0.4|4.2|0.6|1.1
63|Tomato|Tamatar|Lycopersicum esculentum|21|93.5|1.1|0.2|4.1|0.5|0.7
64|Tinda|Tinda|Citrulus fistulosus|23|93.5|1.9|0.1|3.6|0.7|0.6
#Roots and Tubers
65|Beet Root|Chakunder|Beta vulgaris|45|81.0|1.6|0.2|9.9|0.8|0.9
66|Carrots|Gajor|Daucus carota|37|82.5|0.9|0.2|9.2|0.9|0.7
67|Colocasia|Arvi|Colocasia antiquorum|89|69.7|1.9|0.2|21.2|0.8|1.3
68|Garlic Bulb|Lahsen|Allium sativum|121|61.0|3.7|0.3|25.7|0.8|1.2
69|Ginger|Adrak|Zingiber officinale|53|78.1|1.7|0.7|11.3|1.7|1.1
70|Onion|Piaz|Allium|44|83.1|1.4|0.2|9.8|0.7|0.6
71|Potato|Alu|Solanum tuberosum|83|77.1|1.9|0.2|19.3|0.4|0.8
72|Reddish (Radish)|Mooli|Raphanus sativus|23|92.8|1.2|0.1|4.6|0.7|0.8
73|Turnip|Shalgum|Brassica rapa|26|80.4|1.1|0.2|5.9|1.0|0.6
#Spices and Condiments
74|Caraway|Ajvain|Carum capticum|377|6.4|19.1|17.5|43.8|11.9|6.5
75|Cardamon|Lachi|Elettana Cardamomum|326|10.1|12.5|5.1|60.3|9.5|5.4
76|Cinnamon|Dal Chenee|Cinnamonum Zeylanicum|259|8.8|6.1|1.9|64.6|26.5|4.2
77|Cumin Seed|Zera|Cuminum Cyminum|336|12.8|17.6|9.6|34.2|18.7|7.1
78|Liquorice root|Molut|Glycerrhiza glabra|212|9.2|6.3|1.7|43.6|31.5|7.7
79|Clove|Loung|Syzygium Aromaticum|304|9.1|8.1|8.1|63.4|9.1|6.4
80|Turmeric|Haldi|Curcuma domestica|365|11.0|8.5|6.6|67.6|3.2|5.3
81|Coriander|Dhania|Coriandrum sativum|327|11.6|14.6|13.5|27.8|31.9|4.7
82|Pepper Black|Siah Mirch|Piper Nigrum|268|6.4|16.1|2.9|56.9|1.0|17.2
#Fruits
83|Apple|Seb|Malus Sylvestris|57|84.7|0.4|0.3|13.9|0.8|0.3
84|Apricot|Khubani|Prunus armeniaca|53|85.2|0.8|0.3|12.5|0.8|0.6
85|Banana Ripe|Kela|Musa Paradisiaca|96|73.5|1.3|0.4|23.6|0.5|0.8
86|Black Berry|Gurguray|Rubus fruticusus|64|83.0|1.1|0.5|13.0|2.5|0.6
87|Dates Dried|Khajur|Phoenix dectylifera|293|17.7|2.9|0.5|77.3|3.3|1.8
88|Dates Fresh|Khajur|Phoenix dectylifera|131|64.3|1.2|0.4|31.6|2.3|1.0
89|Fig Fresh|Angeer|Ficus Carica|76|80.1|1.2|0.3|17.3|1.7|0.6
90|Grapes (blue)|Angoor|Vitis vinifera blue|74|82.0|0.5|0.3|16.2|1.0|0.5
91|Grapes (green)|Angoor|Vitis vinifera green|71|83.0|0.5|0.3|15.0|1.0|0.6
92|Guava whole|Amrud|Psidium guajava|73|79.9|1.0|0.4|15.3|5.6|0.6
93|Jaman|Jaman|Eugenia Jumbus|82|85.0|1.0|0.2|13.3|0.3|0.5
94|Lemon|Limu|Citrus limon c.v.Lisbon|30|89.4|0.7|0.7|8.5|0.7|0.4
95|Lichi (Lychee)|Lichi|Nephelium Litchi|62|82.8|0.9|0.2|15.3|0.2|0.5
96|Lime|Lime|C.aurantifolia c.v.Khazi|36|89.4|0.6|0.1|7.3|0.6|0.6
97|Lime Sweet|Mitta|C.aurantifolia c.v.Mitta|29|90.2|0.6|0.6|8.0|0.5|0.4
98|Loquat|Khajur|Eriobotrya japonica|45|87.7|0.5|0.2|10.8|0.5|0.4
99|Mango Ripe|Aam|Mangifera indica|64|81.6|0.7|0.3|15.5|0.7|0.5
100|Melon Musk|Sarda|Cucumis melo|29|92.0|0.7|0.2|5.4|0.4|0.6
101|Melon water (Watermelon)|Tarbuz|Citrullus vulgaris|23|93.3|0.4|0.1|5.5|0.2|0.3
102|Mulberry black|Shehtut|Morus nigra|76|80.8|1.4|1.0|15.4|0.9|0.7
103|Mandarin (Kinno)|Kinno|C.reticulata c.v. Kinno|44|86.7|0.7|0.2|11.6|0.6|0.4
104|Mandarin (Narangi)|Narangi|C.reticulata c.v. Narangi|46|87.5|0.8|0.2|10.0|0.4|0.3
105|Orange Sweet|Malta|C.sinesis c.v. Malta|43|87.8|0.8|0.2|10.0|0.8|0.4
106|Peach|Aru|Prunus Persica|47|86.9|0.7|0.2|11.4|0.9|0.5
107|Pear|Nashpati|Pyrus communis|58|84.8|0.6|0.2|13.4|1.3|0.3
108|Persimmon|Amlok|Diospyros Kaki|68|80.7|0.8|0.3|17.0|1.1|0.5
109|Pineapple|Ananos|Ananas Comosus|45|87.4|0.7|0.2|11.0|0.5|0.4
110|Plum|Alucha|Prunus domestica|51|84.9|0.7|0.3|13.4|0.5|0.3
111|Pomegranate|Anar|Punica granatum|66|81.1|1.0|0.4|16.4|2.3|0.5
112|Papaya ripe|Papita|Carica Papaya|43|87.4|0.4|0.3|11.2|0.6|0.3
113|Phalsa|Falsa|Grewia asiatic|78|77.8|1.6|0.5|17.9|1.2|1.1
114|Straw-berry (Strawberry)||Fragaria Spp.|35|90.2|0.7|0.4|7.8|1.4|0.4
115|Zizyphus (Desi Ber)|Desi Ber|Zizyphus jujuba|79|74.8|1.6|0.4|22.4|1.1|0.7
116|Zizyphus (Sova Ber)|Sova Ber|Zizyphus jujuba|67|82.2|1.2|0.3|15.3|0.5|0.6
#Nuts and Dry Fruits
117|Almond|Badam|Prunus amygdalus|613|4.3|18.3|55.0|19.3|2.6|2.8
118|Anise|Sonf|Foeniculum vulgare|345|2.1|17.4|3.5|59.6|13.6|3.8
119|Walnut|Akhrot|Juglans regia|654|3.3|17.5|63.4|13.2|1.9|1.9
120|Betal Nut|Sipari|Areca catechu|390|11.2|4.8|10.4|65.9|13.3|1.4
121|Cashew Nut|Kaju|Anacardium occidentale|528|4.7|20.3|43.7|28.4|1.3|2.5
122|Coconut|Kopra|Cocos nucifera|321|49.9|3.1|29.2|16.4|3.0|0.9
123|Chilgoza roasted|Chilgoza|Pinus gerardiana|572|4.7|17.3|40.0|35.2|1.0|2.4
124|Pistachio|Pista|Pistacia vera|590|4.2|22.5|55.7|14.1|1.7|2.6
125|Popy seed (Poppy seed)|Khash-khash|Papaver somniferum|452|4.7|14.2|2.0|76.8|1.8|5.7
126|Peanut|Mongphali|Pyrus communis|552|4.5|25.0|44.1|23.1|2.5|2.5
127|Sesame seed|Till|Sesamum indicum|580|5.9|19.2|51.6|17.0|3.5|3.1
128|Raisin|Kish Mish|Vitis Vinifera|312|16.8|3.1|0.8|77.1|0.7|2.0
#Dairy Products
129|Butter Milk|Lassi||31|93.9|0.8|1.2|0.6|0.0|0.2
130|Curd|Dahi||52|90.1|2.9|3.1|3.3|0.0|0.7
131|Cheese|Paneer||35|42.4|22.4|26.7|4.2|0.0|4.3
132|Cream|Balai||361|56.4|2.3|38.9|2.2|0.0|0.6
133|Milk Buffalo Fluid whole|||105|82.6|4.5|7.8|4.4|0.0|0.8
134|Milk Cow fluid whole|||66|87.4|3.3|3.9|4.6|0.0|0.7
135|Milk Goat fluid whole|||70|86.6|3.4|3.8|7.1|0.0|0.7
136|Milk Human fluid whole|||62|86.9|1.3|3.9|7.2|0.0|0.2
137|Milk Cow Dried skimmed|||331|3.4|36.4|1.1|52.0|0.0|6.9
138|Milk cow Dried whole|||466|3.7|25.2|25.1|37.2|0.0|5.9
139|Yogurt|||71|83.5|3.5|1.2|5.3|0.0|0.9
140|Ice Cream|||148|67.3|3.9|4.5|22.0|0.0|0.8
#Meat and Meat Products
141|Beef|Gai Ka Ghost|Bos-taurus|244|62.9|17.6|18.6|0.0|0.0|0.9
142|Beef Liver|Kalajee|Bos-taurus|136|70.5|19.1|3.4|5.3|0.0|1.3
143|Beef Kidney|Gurday|Bos-taurus|125|77.2|14.8|5.3|1.5|0.0|1.2
144|Beef heart|Dil|Bos-taurus|112|77.6|15.9|4.4|1.3|0.0|1.1
145|Buffalo meat|Bains ka Ghost|Babalus Buffelus|123|76.4|19.0|3.2|2.0|0.0|1.1
146|Chicken meat|Murghi Ghost|Gallus domesticus|187|68.7|18.8|17.6|0.0|0.0|1.1
147|Duck Meat|Batak Ghost|Anas-boschas domesticus|326|56.3|16.0|27.7|0.0|0.0|0.9
148|Goat meat|Bakri Ghost|Capra hirsus|164|71.5|19.6|11.2|0.1|0.0|1.3
149|Goat Liver|Kalajee|Capra hirsus|152|69.7|19.2|8.3|3.4|0.0|1.4
150|Goat Kidney|Gurday|Capra hirsus|104|77.6|18.0|2.8|0.2|0.0|1.2
151|Goat Heart|Dil|Capra hirsus|126|78.8|11.0|8.3|1.8|0.0|0.6
152|Sheep meat|Domba Ghost||175|69.5|17.5|7.7|1.0|0.0|1.2
153|Pigeon meat|Kabootar Ghost|Clumba domesticus|171|66.8|23.2|8.5|0.0|0.0|1.2
154|Crab|Kaikra|Portunus Pelagicus|88|77.7|16.7|1.7|1.4|0.0|2.1
#Fish
155|Fish (Roa)|Muchli|Labeo rohita|101|75.8|19.0|2.2|2.9|0.0|2.0
156|Fish (Promfret)|Muchli|Labeo rohita|87|77.9|18.9|1.4|1.8|0.0|1.5
157|Fish (Khaga)|Muchli|Labeo rohita|104|76.1|19.7|1.8|1.1|0.0|1.3
158|Fish (Shanghara)|Muchli|Labeo rohita|132|72.4|21.2|3.4|1.8|0.0|1.0
159|Fish (Soal)|Muchli|Ophiocephalus striatus|117|74.5|20.1|2.9|2.2|0.0|1.5
160|Fish (Surmai)|Muchli|Cybiuom Commersonii|103|74.4|21.0|2.2|1.8|0.0|1.5
161|Lobster|Jhenga|Palaemon Spp|91|78.2|18.5|1.3|0.9|0.0|1.5
162|Prawn|Jhenga|Penaeus Spp|96|79.5|16.5|1.3|1.1|1.1|1.5
163|Shrimp|Jhenga|Palaemonidae|102|78.1|17.0|1.0|0.0|0.0|1.5
#Eggs
164|Chicken egg white (Raw)|||50|87.8|10.5|0.1|1.4|0.0|0.6
165|Chicken egg Yolk (Raw)|||350|51.4|16.1|31.0|0.5|0.0|1.8
166|Chicken egg whole (Raw)|||155|72.2|12.2|11.2|0.8|0.0|1.0
167|Chicken egg Boiled|||163|74.3|12.8|11.7|0.8|0.0|0.0
168|Duck egg white Raw|||53|87.1|10.5|0.1|1.6|0.0|0.7
169|Duck egg yolk raw|||365|47.9|13.4|32.1|4.8|0.0|1.8
170|Duck egg whole (Raw)|||183|68.0|12.8|13.5|4.3|0.0|1.2
171|Duck egg boiled|||193|71.3|13.2|14.2|0.7|0.0|0.0
#Fats and Oils
172|Butter|||721|16.5|0.8|80.6|1.1|0.0|0.5
173|Ghee|||874|0.5|0.3|99.1|0.0|0.0|0.1
174|Ghee (buffalo)|||900|0.2|0.2|99.5|0.0|0.0|0.1
175|Lard (Raw)|||899|0.0|0.2|99.9|0.0|0.0|0.0
176|Dalda (Hydrogenated oil)|||892|0.0|0.0|100.0|0.0|0.0|0.0
177|Corn Oil|||900|0.0|0.0|100.0|0.0|0.0|0.0
178|Soybean oil|||887|0.1|0.0|99.9|0.0|0.0|0.0
179|Sunflower oil|||900|0.0|0.0|100.0|0.0|0.0|0.0
180|Coconut oil|||884|0.0|0.0|99.9|0.0|0.0|0.0
181|Cotton oil|||882|0.0|0.0|100.0|0.0|0.0|0.0
182|Olive Oil|||900|0.0|0.0|99.9|0.0|0.0|0.0
183|Groundnut oil|||882|0.0|0.0|100.0|0.0|0.0|0.0
184|Sesame oil|||886|0.1|0.2|99.9|0.1|0.0|0.0
#Sugars, Sweets and Beverages
185|Sugar white|||390|0.4|0.0|0.0|99.5|0.0|0.1
186|Sugar Brown|||371|2.7|0.0|0.0|95.8|0.0|1.5
187|Gur (jaggery)|||310|5.9|0.2|0.0|90.1|0.0|3.6
188|Honey|||310|14.8|0.3|0.2|81.5|0.1|0.2
189|Barfi|||384|3.4|1.5|0.8|92.2|2.5|0.9
190|Jaleebe (Jalebi)|||395|10.8|0.8|9.8|77.6|1.2|0.4
191|Koa (whole buffalo milk)|||401|35.6|14.6|31.2|15.5|0.0|3.1
192|Halwa Sohen|||481|2.4|0.3|19.9|76.3|7.9|0.1
193|Carbonated beverages (Pepsi, Coke, 7-UP)|||39|90.2|0.0|0.0|9.8|0.0|0.0
194|Lemon Juice|||43|89.4|0.3|0.0|10.0|0.0|0.3
195|Mango Juice|||74|85.5|0.4|0.4|12.8|0.5|0.4
196|Coffee Instant (Dry powder)|||134|2.6|0.0|0.0|35.0|0.0|9.7
197|Black Tea leaves dried|||292|8.5|22.4|2.4|59.0|8.4|5.0
198|Green Tea Leaves dried|||300|7.6|26.3|4.8|52.1|8.9|4.7
"""

# Format: Sr|Ca|P|Fe|Zn|Iodine|Thiamin|Riboflavin|Niacin|VitC|B-carotene|VitA|Cholesterol
MIN_TEXT = """
1|48|235|4.4|2.0|-|0.35|0.17|5.5|0|10|0|0
2|12|223|2.2|1.7|45|0.38|0.11|1.9|0|198|47|0
3|13|45|2.0|0.3|-|0.41|0.10|2.1|0|0|140|0
4|13|157|2.2|0.2|-|0.21|0.11|2.1|0|270|0|0
5|26|274|6.5|1.7|-|0.36|0.15|3.3|0|32|0|0
6|46|372|4.2|3.9|16|0.35|0.09|1.6|0|0|0|0
7|36|340|3.0|5.6|-|0.42|0.22|1.6|0|0|0|0
8|18|128|1.5|1.2|-|0.13|0.04|2.0|0|0|0|0
9|4|68|0.6|1.7|-|0.03|0.01|0.3|0|0|0|0
10|16|65|0.8|1.5|-|0.02|0.00|0.5|0|0|0|0
11|20|238|20.2|1.2|-|0.21|0.05|4.0|0|0|0|0
12|31|293|4.5|1.0|-|0.40|0.15|3.5|0|47|0|0
13|38|227|7.5|6.0|-|0.37|0.12|3.1|0|0|0|0
14|35|106|1.9|2.3|-|0.19|0.05|1.9|0|0|0|0
15|32|108|4.5|2.9|-|0.30|0.06|1.8|0|0|0|0
16|27|261|2.6|2.0|8|0.24|0.08|2.4|0|0|0|0
17|20|45|3.2|2.7|8|0.28|0.12|2.6|0|0|0|0
18|34|300|3.3|2.2|-|0.28|0.09|0|0|0|0|0
19|81|56|5.6|2.0|-|0.00|0.00|0|0|0|0|0
20|43|274|4.6|1.8|-|0.00|0.00|0|0|0|0|0
21|17|70|2.7|1.6|-|0.00|0.00|0|0|0|0|0
22|26|186|1.9|1.8|-|0.17|0.06|0.9|0|0|0|0
23|22|69|1.3|1.8|6|1.11|0.06|0.5|0|0|0|0
24|111|411|5.7|3.1|-|0.50|0.26|2.5|6|78|8|0
25|43|170|1.7|2.6|-|0.46|0.28|2.3|2|54|12|0
26|128|330|5.8|3.4|-|0.44|0.19|1.8|8|0|7|0
27|111|194|3.1|2.8|-|0.16|0.19|1.6|0|0|0|0
28|125|433|7.1|3.4|-|0.75|0.18|2.1|0|12|5|0
29|59|157|2.3|2.8|-|0.53|0.20|2.1|0|12|-|0
30|154|439|7.0|2.8|-|0.59|0.17|2.0|4|0|1|0
31|46|169|3.6|2.1|-|0.54|0.16|2.0|5|0|-|0
32|128|348|10.9|3.9|-|0.37|0.26|2.2|3|0|6|0
33|69|121|2.2|3.0|-|0.14|0.20|2.4|0|0|-|0
34|133|315|6.1|2.7|-|0.44|0.25|2.0|10|82|11|0
35|57|176|2.3|2.2|-|0.15|0.19|1.6|2|53|12|0
36|140|227|6.0|2.6|-|0.43|0.22|3.4|10|75|114|0
37|65|84|3.3|2.0|-|0.38|0.20|3.4|18|70|0|0
38|130|272|4.6|2.8|-|0.43|0.19|2.0|3|20|3|0
39|65|137|2.0|2.2|-|0.41|0.19|1.1|0|0|0|0
40|165|363|5.2|1.2|13|0.56|0.18|2.0|2|70|64|0
41|74|200|3.5|0.7|-|0.50|0.16|1.8|25|60|0|0
42|229|545|7.6|4.9|-|1.00|0.30|2.3|0|21|2|0
43|77|506|6.1|5.1|-|1.20|0.19|2.9|0|0|5|0
44|7|54|0.8|-|-|0.03|0.04|0.3|10|28|100|0
45|12|38|0.8|-|-|0.02|0.02|0.6|9|10|21|0
46|21|41|2.0|-|-|0.06|0.04|0.3|64|108|55|0
47|21|39|1.0|0.6|-|0.08|0.05|0.3|6|53|8|0
48|25|43|0.8|0.3|-|0.07|0.07|0.4|48|55|2|0
49|18|24|0.5|0.2|-|0.03|0.04|0.3|24|26|7|0
50|52|45|0.5|0.2|-|0.06|0.05|0.3|57|240|13|0
51|109|35|5.0|-|-|0.08|0.14|0.6|32|660|719|0
52|74|58|1.2|-|4|0.07|0.08|0.8|19|52|70830|0
53|49|33|1.5|0.3|-|0.06|0.11|0.4|12|919|190|0
54|56|54|5.3|-|-|0.02|0.10|1.4|9|0|437|0
55|172|54|8.9|-|-|0.06|0.15|0.5|40|1620|1056|0
56|122|45|4.3|-|-|0.08|0.25|1.1|57|0|0|0
57|184|59|9.0|-|-|0.15|0.39|1.1|27|2388|1090|0
58|9|108|0.7|0.2|-|0.10|0.37|4.6|4|0|26|0
59|12|31|0.9|0.1|-|0.07|0.06|1.0|134|660|63|0
60|13|28|0.6|0.1|-|0.09|0.12|0.7|191|400|42|0
61|27|30|0.6|0.3|-|0.05|0.09|0.6|13|1500|160|0
62|76|84|4.3|0.5|7|0.13|0.40|0.6|57|4991|672|0
63|14|27|0.7|0.1|10|0.07|0.04|0.5|23|424|62|0
64|20|36|1.1|-|-|0.07|0.01|0.4|31|192|0|0
65|31|39|0.7|-|-|0.02|0.04|0.3|7|20|678|0
66|42|24|1.5|0.2|8|0.05|0.05|0.7|10|8836|2813|0
67|29|73|1.1|-|-|0.12|0.03|0.6|3|24|0|0
68|26|122|1.4|1.2|-|0.21|0.06|0.3|9|0|0|0
69|17|59|1.7|0.3|-|0.01|0.03|1.5|3|46|0|0
70|29|47|0.7|0.2|82|0.05|0.03|0.3|10|9|0|0
71|9|47|0.8|0.4|9|0.10|0.04|1.3|15|24|0|0
72|33|28|1.1|0.3|-|0.03|0.03|0.3|26|4|912|0
73|33|30|0.46|0.3|-|0.04|0.05|0.5|25|15|0|0
74|1147|483|15.5|5.5|-|0.00|0.00|0.0|0|0|36|0
75|75|182|19.7|0.15|-|0.87|0.70|1.2|0|0|0|0
76|415|69|15.0|2.0|-|0.10|0.40|2.4|0|0|26|0
77|970|431|25.3|4.8|-|0.55|0.36|2.6|3|522|127|0
78|578|264|49.8|-|-|0.00|0.00|0.0|0|0|0|0
79|705|132|5.5|1.1|-|0.10|0.18|2.1|0|253|53|0
80|145|268|16.8|4.4|-|16.8|0.05|0.1|3|80|0|0
81|590|380|16.7|4.7|-|0.22|0.35|1.1|0|942|0|0
82|280|277|20.8|1.4|-|0.00|0.00|0.0|0|0|19|0
83|11|10|0.6|0.1|8|0.03|0.03|0.2|8|39|5|0
84|23|24|0.9|0.3|-|0.04|0.05|0.7|10|1667|261|0
85|12|30|0.7|0.2|-|0.03|0.05|0.6|10|98|8|0
86|20|27|2.8|0.3|-|0.10|0.01|12.5|9|7|16|0
87|46|68|3.0|0.2|-|0.04|0.07|1.2|2|0|2|0
88|37|35|0.8|0.3|-|0.07|0.05|0.6|12|0|5|0
89|82|32|2.1|0.2|-|0.06|0.05|0.5|2|82|14|0
90|23|22|0.9|0.1|-|0.10|0.03|0.2|6|30|7|0
91|20|28|0.7|0.1|-|0.10|0.06|0.2|4|50|7|0
92|20|26|0.9|0.2|-|0.05|0.07|1.0|217|160|79|0
93|6|19|1.0|-|-|0.00|0.01|0.2|21|0|0|0
94|36|19|0.4|0.1|-|0.04|0.02|0.1|52|14|3|0
95|10|29|0.3|0.1|-|0.04|0.05|0.5|40|0|0|0
96|15|15|0.3|0.1|-|0.02|0.02|0.1|30|12|1|0
97|29|16|0.3|0.1|-|0.04|0.03|0.2|47|9|2|0
98|23|15|0.9|0.1|-|0.03|0.04|0.2|5|854|153|0
99|12|15|0.5|0.1|-|0.06|0.05|0.6|37|1280|389|0
100|20|16|0.9|0.1|-|0.04|0.03|0.6|30|1500|322|0
101|6|9|0.2|0.1|-|0.03|0.03|0.2|6|180|37|0
102|52|32|2.7|0.1|-|0.04|0.08|0.7|29|0|3|0
103|23|20|0.5|0.2|18|0.63|0.05|0.3|25|800|98|0
104|28|19|0.4|0.3|18|0.06|0.03|0.3|35|1000|92|0
105|18|18|0.5|0.1|18|0.07|0.03|0.4|43|300|21|0
106|11|24|1.0|0.1|-|0.02|0.04|0.7|9|59|54|0
107|14|21|0.6|0.1|4|0.03|0.03|0.4|6|55|2|0
108|17|22|0.4|0.1|-|0.04|0.05|0.4|21|2604|217|0
109|15|16|0.7|0.1|-|0.06|0.03|0.3|25|18|2|0
110|12|16|0.6|0.1|-|0.03|0.04|0.4|10|126|32|0
111|15|28|0.8|0.1|-|0.06|0.05|0.4|13|19|0|0
112|20|18|0.4|0.1|-|0.03|0.04|0.3|59|666|28|0
113|45|39|3.2|-|-|0.06|0.00|0.3|22|418|0|0
114|26|32|0.9|0.13|-|0.04|0.04|0.3|46|40|533|0
115|28|31|2.4|0.2|-|0.02|0.04|0.7|66|20|15|0
116|12|11|2.5|0.1|-|0.02|0.04|0.7|76|21|0|0
117|263|467|4.5|3.4|17|0.25|0.60|4.5|0|0|1|0
118|1180|330|3.6|5.3|-|0|0|0|0|0|31|0
119|94|334|2.5|3.1|-|0.45|0.09|2.4|4|0|4|0
120|293|103|4.2|-|-|0.21|0.40|1.3|0|0|0|0
121|37|442|3.3|5.6|-|0.46|0.24|1.9|1|40|0|0
122|24|129|2.0|1.1|-|0.07|0.03|0.6|3|0|0|0
123|100|375|3.1|-|-|0.32|0.30|3.6|0|0|0|0
124|130|420|6.0|2.2|-|0.70|0.19|1.6|0|26|55|0
125|969|638|5.8|6.2|-|0.88|0.00|0.9|0|0|0|0
126|70|362|2.6|1.8|-|0.82|0.21|14.8|0|37|0|0
127|694|429|16.9|7.8|-|0.77|0.41|5.3|0|60|1|0
128|41|78|4.1|0.3|-|-|0.08|0.5|1|0|1|0
129|30|30|0.8|0.4|-|0.04|0|0|0|0|8|4
130|130|95|0.3|-|-|0.05|0.16|0.1|0|0|0|0
131|545|300|2.0|3.1|27|0.05|0.40|0.3|0|400|278|105
132|60|50|0.1|-|7|0.03|0.14|0.1|1|144|252|37
133|173|103|0.2|0.2|-|0.05|0.12|0.1|1|26|53|19
134|120|87|0.3|0.2|11|0.04|0.16|0.2|1|28|44|14
135|150|120|0.1|0.4|-|0.04|0.12|0.3|1|0|56|11
136|32|19|0.2|0.2|-|0.02|0.05|0.2|5|0|64|14
137|1272|1017|1.4|4.1|7|0.37|1.80|1.0|7|0|8|20
138|938|739|0.6|3.3|-|0.28|1.36|0.9|7|0|280|97
139|166|142|0.4|0.6|-|0.03|0.14|0.1|0|5|30|13
140|122|105|0.1|0.7|-|0.04|0.19|0.1|1|23|117|59
141|12|161|2.4|1.0|-|0.06|0.23|4.4|0|621|0|99
142|6|322|7.4|3.9|150|0.31|1.59|12.1|32|2600|12301|354
143|13|206|6.7|1.9|-|0.32|1.90|6.3|14|0|264|285
144|6|164|4.3|2.4|-|0.41|0.32|6.7|3|8|0|140
145|12|188|3|1.9|-|0.07|0.35|4.1|0|0|0|46
146|15|187|1.9|1.5|67|0.08|0.16|7.6|0|42|16|70
147|14|181|1.6|1.9|-|0.09|0.22|5.5|0|0|24|77
148|10|163|2.2|4.5|-|0.16|0.18|4.5|0|0|0|84
149|8|395|5.8|-|-|0.42|3.30|18|47|2850|4091|350
150|18|264|6.4|-|-|0.45|1.60|8|7|0|0|0
151|10|100|4.2|-|-|1.50|2.01|22.7|8|0|0|0
152|7|171|2.2|-|-|0.13|0.19|4.5|0|0|0|98
153|12|290|3.4|2.7|-|0.11|0.28|5.3|0|0|28|90
154|116|168|1.8|3.5|33|0.08|0.03|0.2|0|45|2|78
155|105|90|1.1|1.3|-|0.05|0.07|0.7|0|22|0|60
156|150|225|0.9|1.2|-|0.10|0.15|2.6|0|20|0|0
157|40|80|0.2|1.1|-|0.04|0.10|2.2|0|30|0|0
158|36|75|0.9|1.0|-|0.08|0.12|1.8|0|40|0|0
159|88|120|0.7|1.3|24|0.12|0.08|2.0|0|20|0|50
160|92|165|1.8|1.2|-|0.13|0.20|0.8|3|30|26|0
161|60|214|1.0|3.0|9|0.01|0.80|3.0|2|0|28|95
162|120|217|1.0|1.3|-|0.03|0.80|3.0|0|0|11|0
163|257|267|1.6|1.2|-|0.85|0.12|2.2|1|0|18|147
164|9|11|0.4|0.01|-|0.01|0.30|0.1|0|0|0|0
165|150|538|6.5|3.1|-|0.23|0.42|0.1|0|626|584|1281
166|54|210|2.7|1.1|-|0.10|0.29|0.1|0|224|191|425
167|63|227|3.2|1.1|-|0.10|0.37|0.1|0|0|168|424
168|5|7|0.0|1.4|-|0.00|0.00|0.2|0|0|0|0
169|145|326|5.0|3.2|-|0.51|0.91|0.2|0|695|1992|0
170|56|204|2.9|1.4|-|0.15|0.35|0.2|0|198|420|884
171|63|220|3.6|1.2|-|0.13|0.34|0.2|0|0|467|0
172|25|22|0.2|0.1|26|0.01|0.12|0.1|0|480|754|219
173|2|3|0.0|-|-|0.00|0.00|0.0|0|450|576|0
174|0|0|0.0|-|-|0.00|0.00|0.0|0|570|590|80
175|0|0|0.0|0.1|-|0|0|0|0|0|0|95
176|0|0|0.0|-|-|0|0|0|0|0|0|0
177|0|0|0.0|0.0|-|0|0|0|0|0|0|0
178|0|0|0|0.02|-|0|0|0|0|0|0|0
179|0|0|0|-|-|0|0|0|0|0|0|0
180|2|3|0|0|-|0|0|0|0|0|0|0
181|0|0|0|0|-|0|0|0|0|0|0|0
182|0|0|0|0.1|-|0|0|0|0|0|0|0
183|0|0|0|0|-|0|0|0|0|0|0|0
184|10|5|0.1|0|-|0.01|0.07|0.1|0|0|0|0
185|6|1|0.6|0.0|2|0|0|0|0|0|0|0
186|80|30|2.8|2.9|2|0.01|0.03|0.2|0|0|0|0
187|45|40|3.1|0.0|2|0|0|0|3|0|0|0
188|6|11|0.9|0.4|-|0.01|0.04|0.2|0|0|0|0
189|76|15|1.7|0.2|-|0|0|0|0|0|0|0
190|70|14|1.6|0.0|-|0|0|0|0|0|0|0
191|650|420|5.8|-|-|0|0|0|0|0|0|0
192|8|7|1.0|-|-|0|0|0|0|0|0|0
193|0|0|0.0|0.01|3|0|0|0.0|0|0|0|0
194|6|18|0.1|0.1|-|0.02|0|0.1|5|0|2|0
195|14|16|1.3|0.2|-|0.08|0.06|0.5|0|0|0|0
196|179|383|5.6|0.4|-|0.00|0.21|30.6|0|0|0|0
197|319|327|24.3|3.2|-|0.06|0.78|7.3|9|2700|0|0
198|243|413|18.9|0.03|-|0.37|1.30|4.9|230|8400|0|0
"""

# Values that look like misprints in the printed book (kept as printed, but flagged to the LLM).
QUIRKS = {
    (131, "energy"): "is printed as 35 kcal, which looks inconsistent with its 22.4 g protein and 26.7 g fat (probable misprint in the source)",
    (80, "thiamin"): "is printed as 16.8 mg, which looks like a misprint in the source",
    (52, "vita"): "is printed as 70830 RE, which looks unusually high (possible misprint in the source)",
}

# Traditional dishes: no, name, (energy kcal, moisture g, protein g, fat g, carb g, fibre g, ash g, calcium mg, iron mg, vitC mg)
TRAD_FIELDS = ["Energy (kcal)", "Moisture (g)", "Protein (g)", "Fat (g)", "Carbohydrates (g)", "Fibre (g)", "Ash (g)",
               "Calcium (mg)", "Iron (mg)", "Vitamin C (mg)"]
TRAD = [
    (1, "Chapati", (282, 31.0, 9.7, 2.0, 54.7, 1.0, 1.6, 0.5, 0.2, 0.9),
     "Wheat flour 200 g (1 cup); iodized salt (1/2 teaspoon) 12 g as printed; water as needed to make a dough.",
     "Add salt to flour and knead with water till the dough is soft. Leave for 5 to 10 minutes. Make small round balls and press into round flat bread. Bake on an iron plate at medium flame."),
    (2, "Daal Masoor Curry (lentil curry)", (96, 75.1, 5.2, 2.5, 12.6, 1.0, 1.2, 0.8, 1.1, 3.0),
     "Lentil (daal masur) 250 g (1 cup); ghee/oil 40 g (4 tablespoon); garlic crushed 3 g (3 cloves). Spices: iodized salt 4 g (1 teaspoon), red chilli powder 2 g (1/2 teaspoon), turmeric powder 1 g (1/4 teaspoon), cumin seeds 2 g (1/2 teaspoon). Water 1000-1200 ml (4-5 cups).",
     "Soak lentil in 2 cups of water for one hour. Add the spices and rest of the water and cook until tender; mix well with a spoon. Brown garlic in oil and add cumin seeds. Pour over the prepared lentil. Serve hot with rice or chapati."),
    (3, "Alu Ghosht (potato meat curry)", (120, 73.0, 7.0, 4.0, 13.0, 2.0, 1.0, 1.1, 0.5, 1.4),
     "Beef 250 g; ghee/oil 50 g (5 tablespoon); potatoes cut into pieces 200 g (2 medium); onion chopped 100 g (1 medium); tomato chopped 100 g (1 medium); garlic crushed 5 g (5 cloves); ginger paste 2 g; coriander leaves 2 g (2 teaspoon). Spices: iodized salt 4 g, red chilli powder 2 g, coriander powder 4 g, garam masala powder 2 g. Water 1200-1500 ml (5-6 cups).",
     "Fry onions, garlic and ginger in oil. Add meat, tomatoes and all the spices with 2 cups of water. Cook until meat is almost tender. Add potatoes and remaining water. Cook till potatoes are tender and gravy thickens. Sprinkle garam masala and coriander leaves and serve hot."),
    (4, "Kalool (kidney bean curry)", (162, 58.0, 11.7, 1.5, 24.3, 2.5, 2.0, 1.0, 0.8, 2.1),
     "Red kidney beans 500 g (2 cups); onion chopped 100 g (1 medium); garlic crushed 5 g (5 cloves); tomatoes chopped 150 g (2 medium); ghee/oil 40 g (4 tablespoon). Spices: coriander leaves, iodized salt, red chilli powder, coriander powder, baking soda (about 4 g each, 1 teaspoon). Water 1200-1500 ml (5-6 cups).",
     "Soak beans in water with soda for 2 hours. Boil until beans are tender. Fry onions and garlic in oil. Mix tomatoes and all the spices. Cook until tomatoes are tender. Mix the boiled beans and cook for 5-10 minutes. Sprinkle coriander leaves and serve hot."),
    (5, "Kofta (meat balls)", (152, 65.0, 13.5, 4.0, 14.5, 0.0, 3.0, 1.1, 1.0, 0.3),
     "For kofta: minced beef 250 g; onion 100 g (1 medium); green chillies 15 g (2); ginger 2 g; salt, chilli powder, garam masala 2 g each; chickpea powder 8 g (2 teaspoon); poppy seed powder 2 g. For curry: ghee/oil 50 g (5 tablespoon); onion 100 g; tomato 100 g; garlic 5 g (5 cloves); ginger paste 2 g; coriander 2 g; salt, red chilli powder, turmeric 1 g, coriander powder 4 g, garam masala 2 g; water 1000-1200 ml (4-5 cups).",
     "Chop all kofta ingredients in an electric chopper for 4-5 minutes. Make small meat balls and keep aside. For the curry, fry onions, garlic and ginger in oil. Add the spices and tomatoes with 1/2 cup water. Cook till onion and tomatoes are tender. Add the meat balls and cook for 1/2 hour. Sprinkle garam masala and coriander leaves and serve hot."),
    (6, "Pulao Ghosht (rice with beef)", (179, 62.0, 11.0, 6.0, 18.9, 1.1, 1.0, 1.0, 0.3, 0.0),
     "Beef 250 g; rice 400 g (3 cups); ghee/oil 50 g (5 tablespoon); onion chopped 100 g (1 medium); garlic crushed 5 g (5 cloves); ginger paste 2 g; tomato chopped 100 g (1 medium). Spices: iodized salt 4 g, red chilli powder 2 g, garam masala powder 2 g. Water 1500-2000 ml (9-10 cups).",
     "Boil meat with water, iodized salt and garlic until nearly tender; take meat out of the soup and set aside. Brown onions in oil. Add ginger, tomatoes, meat and all the spices; fry meat well. Add rice and soup. Cook until all the water is absorbed and rice is well done. Serve hot."),
    (7, "Shami Kabab", (137, 68.0, 10.2, 3.0, 16.3, 0.0, 2.5, 1.0, 0.9, 0.4),
     "Minced beef 500 g; daal channa 250 g (1 cup); onion 100 g (1 medium); garlic 8 g (8 cloves); ginger 10 g; ghee/oil 40 g (4 tablespoon); eggs 2. Spices: iodized salt 8 g, red chilli powder 6 g, coriander powder 8 g, garam masala powder 4 g. Water 1000 ml (4 cups).",
     "Boil minced meat, daal channa, onion, ginger and garlic with water and all the spices till meat and daal are tender and water dries. Chop them in an electric chopper for 4-5 minutes. Make small round cakes. Dip in beaten egg and fry in oil till brown. Serve hot."),
    (8, "Chapal Kabab", (134, 74.0, 5.0, 6.5, 12.8, 1.5, 1.3, 0.3, 1.5, 0.2),
     "Minced beef 250 g; onion chopped 150 g (2 medium); green chillies chopped 20 g (2); ghee/oil 40 g (4 tablespoon); eggs 2. Spices: iodized salt 4 g, red chilli powder 4 g, coriander powder 4 g, garam masala powder 2 g.",
     "Add all the ingredients to the minced meat and mix well. Make medium size round cakes and fry them well in oil. Serve hot."),
    (9, "Chicken Curry", (167, 68.0, 9.8, 8.5, 11.7, 0.0, 1.0, 3.0, 0.5, 0.0),
     "Chicken 500 g; ghee/oil 100 g (10 tablespoon); onion chopped 200 g (2 medium); tomatoes chopped 200 g (2 medium); garlic crushed 10 g (10 cloves); ginger crushed 5 g. Spices: iodized salt 4 g, red chilli powder 4 g, coriander powder 4 g, turmeric powder 1 g, garam masala powder 2 g. Water 500 ml (2 cups).",
     "Fry chicken pieces in oil and keep aside. In the same oil fry onions, ginger and garlic. Add spices and tomatoes and fry well so it resembles a paste. Add chicken pieces and cook until chicken is almost tender. Add water and simmer for 10 minutes. Add garam masala and coriander leaves and serve hot."),
    (10, "Haleem", (156, 62.4, 10.2, 2.0, 23.2, 1.0, 1.0, 31.0, 1.2, 8.6),
     "Beef boneless 1000 g; mung daal, masur daal, channa daal, mash daal (125 g each, 1 cup each); wheat grains crushed (dalia) 125 g; oat grains crushed 125 g; rice 50 g (1/2 cup); ghee/oil 80 g (8 tablespoon); onion chopped 150 g (3 medium); tomatoes chopped 150 g (3 medium); garlic 10 g (10 cloves); ginger crushed 10 g; mint leaves 8 g; lemon (2). Spices: iodized salt 8 g, red chilli powder 6 g, coriander powder 8 g, turmeric powder 2 g, garam masala 4 g. Water 500 ml (2 cups).",
     "Boil all daals till tender, mash them and keep aside. Fry 1 onion and garlic in half of the oil. Add meat, tomatoes, rest of the water and all the spices. Cook till meat becomes tender. Add mashed daals and mash again with the meat. Fry rest of the onions in oil and pour over the prepared haleem. Garnish with mint leaves and lemon and serve hot."),
    (11, "Machli (fried fish)", (237, 58.0, 23.7, 14.2, 1.8, 0.3, 1.1, 42.0, 1.5, 0.2),
     "Fish cleaned and cut into pieces 500 g (1 medium); ghee/oil 80 g (8 tablespoon); garlic crushed 15 g (15 cloves). Spices: iodized salt 4 g, red chilli powder 2 g, coriander powder 4 g, garam masala 2 g, ajwain 1 g; vinegar 40 ml (4 tablespoon).",
     "Salt the fish, let it stand for one hour and then wash thoroughly. Mix all spices with crushed garlic and vinegar. Add spices to the fish and mix well. Fry in hot oil until brown. Serve hot."),
    (12, "Sajji (roasted meat)", (157, 60.5, 17.2, 6.6, 1.5, 0.0, 1.2, 15.0, 1.8, 0.0),
     "Lamb's leg 500 g (1 piece); iodized salt 12 g (3 teaspoon); ghee/oil 40 g (4 tablespoon).",
     "Salt the lamb's leg and pierce a rod in it. Light the coal fire. Arrange the lamb's leg around it. Rub oil on the lamb's leg from time to time. When the meat is well done, take it out of the rod and serve hot."),
    (13, "Biryani (rice with meat)", (197, 57.6, 9.1, 6.7, 23.8, 0.8, 1.2, 52.0, 0.9, 3.6),
     "Chicken meat 250 g; rice 200 g (2 cups); onion chopped 100 g (1 medium); tomato chopped 100 g (1 medium); garlic crushed 5 g (5 cloves); potato cut into pieces 80 g (1 small); ghee/oil 50 g (5 tablespoon). Spices: iodized salt 4 g, red chilli powder 2 g, coriander powder 4 g, turmeric powder 1 g, garam masala powder 4 g. Water 2000 ml (8 cups).",
     "Fry onion and garlic in oil. Add all the spices, meat and tomatoes and cook well. Add two cups of water and potatoes; cook until meat and potatoes are tender and set aside. Cook rice with water until half done, strain and set aside. Mix rice and meat. Cook over low heat for 30 minutes and serve hot."),
    (14, "Halwa Suji (semolina sweet)", (337, 21.0, 2.9, 12.0, 52.1, 12.0, 0.2, 0.7, 0.1, 0.0),
     "Semolina (suji) 150 g; ghee 100 g (10 tablespoon); sugar 120 g (12 tablespoon); cardamom 4 g (1 teaspoon); water 500 ml (2 cups).",
     "Fry cardamom in ghee. Add semolina and fry well till it becomes golden brown. Add sugar and fry well. Add hot water and let it simmer for 15-20 minutes till cooked. Serve hot."),
    (15, "Zarda (sweet rice)", (246, 43.0, 4.5, 4.0, 46.5, 0.5, 1.5, 0.4, 0.5, 0.3),
     "Rice 250 g (2 cups); sugar 200 g (1.5 cups); ghee/oil 50 g (5 tablespoon); cardamom 2 g (1/2 teaspoon); almonds and pistachio 50 g (5 tablespoon); orange food colour 1 g; water 1000 ml (4 cups).",
     "Boil rice with the food colour in 8 glasses of water till half done. Strain and set aside. Fry cardamom in oil, add sugar and a little water. Add rice and simmer on low flame for 10-15 minutes. Add almonds and pistachio on top. Serve hot."),
    (16, "Kheer (rice pudding)", (125, 72.2, 3.6, 2.7, 18.2, 0.2, 1.1, 137.0, 0.2, 1.7),
     "Whole milk 500 ml (2 cups); cream 125 g (1/2 cup); sugar 125 g (1/2 cup); rice 100 g (1 cup); cardamom 2 g (1/2 teaspoon); almond and pistachio 20 g (2 tablespoon); water 500 ml (2 cups).",
     "Boil rice in water. Mash rice and add milk and cream. Cook till it becomes creamy. Add sugar and cook well. Add cardamom, almonds and pistachio. Chill and serve."),
    (17, "Halwa Gajjar (carrot sweet)", (410, 22.6, 5.1, 24.2, 42.0, 2.1, 1.8, 150.0, 1.1, 2.0),
     "Red carrots shredded 500 g (3-4); sugar 250 g (1 cup); ghee 250 g (1.5 cup); milk 1000 ml (4 cups); cardamom 2 g (1/2 teaspoon); almond and pistachio 20 g (2 tablespoon).",
     "Boil carrots with milk till the milk becomes dry and carrots tender. Add sugar and cook well. Add ghee and cardamoms and cook till the mixture leaves the ghee. Add almonds and pistachio and serve hot."),
]

# Weaning / supplementary food mixes: name, ingredients, method, (energy kcal, protein g, fat g, calcium mg, phosphorus mg, iron mg)
WEANING = [
    ("Kitchri (weaning food)", "Rice 60 g; dal mung 30 g; iodized salt to taste; fat/oil (fortified with Vitamin A) 5 g.",
     "Clean and wash rice and dal mung and soak for 1/2 hour. Take one cup of water, rice, dal mung and iodized salt in a deep saucepan. Cook on medium flame for 20-25 minutes till rice and dal become soft. Mash these, add one teaspoon of hot oil/fat, remove from the flame and serve warm.",
     (300, 11.4, 5.2, 120, 500, 6)),
    ("Rice Kheer (weaning food)", "Rice 30 g; milk 120 ml; sugar 5 g.",
     "Clean, wash and soak rice for 1/2 hour. Add 1/2 cup of water and rice in a deep saucepan and cook on medium flame for 20-25 minutes till rice is soft. Mash rice with a spoon or electric blender. Mix sugar and milk and cook again on medium flame for 10 minutes till soft and creamy. Serve warm.",
     (220, 5.2, 3.0, 150, 180, 3)),
    ("Feerni (weaning food)", "Wheat flour-suji (semolina) 20 g; milk 120 ml; sugar 5 g.",
     "Fry suji without oil in a deep saucepan till it becomes brown. Add milk and sugar and cook on medium flame for 10-15 minutes till it becomes soft and creamy. Turn off the flame and serve warm.",
     (200, 5.2, 3.0, 150, 250, 3)),
    ("Wheat Dalia (weaning food)", "Dalia (shredded wheat) 20 g; milk 120 ml; sugar 5 g; water 200 ml.",
     "Thoroughly clean dalia and soak for 1/2 hour. Add 1 cup of water and dalia in a deep saucepan. Cook on low flame for 15-20 minutes till tender. Turn off the flame, add milk and sugar and serve warm.",
     (400, 8.4, 6.0, 300, 380, 2)),
    ("Banana Kheer (weaning food)", "Banana 80 g; milk 120 ml; sugar 5 g.",
     "Mash the peeled banana with a spoon, add boiled milk and sugar. Mix to a creamy consistency and serve.",
     (200, 3.0, 2.8, 160, 140, 1.5)),
    ("Supplementary Food Mix Recipe-1", "Wheat flour 30 g; roasted channa 30 g; fat/oil 10 g; gur, raw sugar or refined sugar 30 g.",
     "Fry wheat flour with oil/fat in a deep saucepan till brown. Grind channa and sugar in a grinder. Mix these with the fried wheat flour and serve.",
     (460, 10.4, 12.0, 52, 160, 4)),
    ("Supplementary Food Mix Recipe-2", "Wheat flour 40 g; groundnuts 40 g; gur, raw sugar or refined sugar 20 g.",
     "Fry wheat flour in a deep saucepan. Grind roasted groundnuts and sugar in a grinder. Mix these with fried wheat flour and serve.",
     (520, 13.8, 12.2, 60, 260, 3)),
    ("Supplementary Food Mix Recipe-3", "Dal channa 35 g; groundnut 35 g; gur, raw sugar or refined sugar 30 g.",
     "Grind roasted dal channa, roasted groundnut and gur/refined sugar in a grinder. Mix these and serve.",
     (610, 16.4, 15.8, 100, 200, 4)),
    ("Supplementary Food Mix Recipe-4", "Wheat flour 30 g; groundnut 20 g; dal mung 20 g; gur, raw sugar or refined sugar 30 g.",
     "Fry wheat flour in a pan till it becomes brown. Roast dal mung and groundnuts in a separate saucepan. Grind the roasted dal mung, groundnuts and sugar in a grinder and mix with the fried wheat flour and serve.",
     (440, 14.1, 11.7, 65, 170, 3)),
]

GENERAL_DOCS = [
    ("About the table",
     "ABOUT THIS TABLE: 'Food Composition Table for Pakistan (Revised 2001)' was produced by the Department of Agricultural Chemistry, NWFP Agricultural University, Peshawar, with UNICEF Islamabad and the Ministry of Planning and Development, Government of Pakistan (Prof. Dr. Tajammal Hussain). It covers about 200 food commodities in 13 groups (cereals, legumes, vegetables, roots and tubers, spices and condiments, fruits, nuts and dry fruits, dairy, meat, fish, eggs, fats and oils, sugars/sweets/beverages), plus weaning and supplementary food mixes for infants and children and 17 traditional Pakistani dishes. Nutrients: energy, moisture, protein, fat, carbohydrate, fibre, ash, calcium, phosphorus, iron, zinc, iodine, thiamin, riboflavin, niacin, vitamin C, beta-carotene, vitamin A and cholesterol. It revises the 1985 table and adds zinc, iodine, vitamin A, beta-carotene and cholesterol."),
    ("Units and how to read the table",
     "UNITS AND READING THE TABLE: All food values are per 100 g of edible portion. Energy in kcal; moisture, protein, fat (lipid), carbohydrate, fibre and ash in g; calcium, phosphorus, iron, zinc, thiamin, riboflavin, niacin, vitamin C and cholesterol in mg; iodine in ppm; beta-carotene in mcg; vitamin A in R.E. (retinol equivalents). A dash (-) means the value was not reported. To scale to a portion: value x grams eaten / 100."),
    ("Methodology: sampling and analysis",
     "METHODOLOGY: Data were compiled from analyses by laboratories in Pakistan and elsewhere; weaning/supplementary mixes and traditional dishes were prepared and analysed at NWFP Agricultural University, Peshawar, using local home methods and AOAC (1994) methods. Samples of each commodity were bought from various markets and mixed into a composite sample. Energy: adiabatic bomb calorimeter. Moisture: direct heating at 110 C in an oven. Protein: Kjeltec auto-analyser, nitrogen multiplied by a conversion factor (crude protein). Crude fat: Soxtec with petroleum ether. Crude fibre: Tecator Fibertec system. Ash: ignition at 550-600 C. Carbohydrate: by difference (100 minus moisture, protein, fat, ash and fibre). Phosphorus: colorimetry after acid digestion. Calcium, iron and zinc: atomic absorption spectrophotometer after wet digestion. Iodine: spectrophotometric and ion selective electrode method. Thiamin and riboflavin: fluorometry. Niacin: colorimetric after cyanogen bromide reaction. Vitamin C: 2,6-dichlorophenol-indophenol dye method. Vitamin A and beta-carotene: HPLC. Cholesterol: gas liquid chromatography."),
    ("Comparison with the 1985 table",
     "STATISTICAL COMPARISON 2001 vs 1985 (Appendix 18): Paired t-tests showed mean energy of cereals fell from 324.52 kcal (1985) to 320.91 kcal (2001), not statistically significant. Moisture changed significantly in roots and tubers and dairy; protein changed significantly in nuts and dry fruits and eggs; fat and carbohydrate changed significantly in fruits and condiments, and sweets differed in fat. Calcium changed significantly in vegetables and meat; phosphorus in condiments, nuts and dry fruits and meat; iron in fruits; thiamin in legumes; riboflavin in vegetables; niacin in vegetables and meat; vitamin C in nuts, dairy and fish. No significant difference in beta-carotene. Differences may be due to varietal differences, different analytical methods and the 16 years between tables."),
    ("Preface: nutrition situation in Pakistan",
     "PREFACE (nutrition situation in Pakistan, as stated in the book): Malnutrition remains a major problem. The number of malnourished children was estimated at 8 million at the start of 2000. One-third of pregnant women are malnourished and about one-fourth of newborns have low birth weight. Maternal malnutrition affects 34 percent of pregnant women who are severely underweight, and 48 percent of lactating women have a caloric intake below 70 percent of the recommended level. Vitamin A deficiency affects about 30 percent of children (NWFP micronutrient survey). Iron deficiency anaemia is a serious problem among children and women of reproductive age. Over 70 percent of the population in the Northern Areas suffer from iodine deficiency disorders, and as many as 40 million people in the country might be affected. The national dietary intake pattern is below the FAO recommended level."),
    ("Table 1: Desirable dietary pattern",
     "TABLE 1 - DESIRABLE DIETARY PATTERN (percent share of calories / grams per day). FAO: Cereals 40.0% / 240 g; Pulses 6.0% / 38 g; Animal products 20.0% / 200 g; Added fats 10.0% / 23 g; Sugar 12.0% / 65 g; Vegetables and fruits 10.0% / 350 g; Others 1.0% / 30 g; total 2100 kcal and 71.5 g protein. 1999 Dietary intake pattern (FBS 1990 household integrated survey): Cereals 58.4% / 348 g; Pulses 2.4% / 14 g; Animal products 8.3% / 80 g; Added fats 15.4% / 37 g; Sugar 11.6% / 66 g; Vegetables and fruits 3.1% / 108 g; Others 2 g; total 1900 kcal and 53.2 g protein. 2000 Benchmark (adopted for Pakistan): Cereals 52.0% / 314 g; Pulses 5.0% / 31 g; Animal products 15.0% / 148 g; Added fats 10.0% / 23 g; Sugar 12.0% / 67 g; Vegetables and fruits 6.0% / 220 g; total 2150 kcal and 66.8 g protein."),
    ("Table 2: Pakistani food basket (2100 kcal)",
     "TABLE 2 - PAKISTANI FOOD BASKET BASED ON 2100 CALORIES (grams per day): 1 Wheat (atta) 300 g; 2 Rice 60 g; 3 Other cereals 15 g; 4 Pulses 30 g; 5 Meat products 40 g; 6 Dairy products 150 g; 7 Fats 30 g (printed 'Fats Sugar'); 8 Sugar 50 g; 9 Fruits and vegetables 100 g. Food and dietary requirements vary by age, sex, physical activity and physiological state (pregnancy, lactation, infections, convalescence need more energy)."),
    ("Table 3: Recommended daily allowances - children",
     "TABLE 3 - RECOMMENDED DAILY ALLOWANCES (RDA) FOR PAKISTANI POPULATION, children both sexes (age; weight kg; energy kcal; protein g; vitamin A RE; vitamin D ug; iron mg; iodine ug; zinc mg): 0-1 yr: 7.3 kg, 820 kcal, 12 g, 350 RE, 10 ug, 15 mg, 50 ug, 15 mg. 1-3 yr: 11.9 kg, 1250 kcal, 23 g, 400 RE, 10 ug, 20 mg, 90 ug, 15 mg. 3-5 yr: 15.9 kg, 1510 kcal, 26 g, 400 RE, 8.3 ug, 20 mg, 90 ug, 15 mg. 5-7 yr: 19.6 kg, 1710 kcal, 30 g, 400 RE, 4.2 ug, 20 mg, 90 ug, 15 mg. 7-10 yr: 25.9 kg, 1880 kcal, 38 g, 400 RE, 2.5 ug, 25 mg, 120 ug, 15 mg. Source: Nutrition in Growth and Health, Mushtaq Khan and Mushtaq Khan (1980)."),
    ("Table 3: Recommended daily allowances - boys and girls",
     "TABLE 3 - RDA, children boys (age; weight; energy; protein; vitamin A; vitamin D; iron; iodine; zinc): 10-12 yr (printed '1042'): 34.0 kg, 2170 kcal, 50 g, 500 RE, 2.5 ug, 35 mg, 120 ug, 15 mg. 12-14: 43.2 kg, 2360 kcal, 64 g, 600 RE, 2.5 ug, 35 mg, 150 ug, 15 mg. 14-16: 54.5 kg, 2620 kcal, 75 g, 600 RE, 2.5 ug, 30 mg, 150 ug, 15 mg. 16-19: 63.6 kg, 2820 kcal, 84 g, 600 RE, 2.5 ug, 30 mg, 150 ug, 15 mg. Children girls: 10-12: 35.4 kg, 1925 kcal, 52 g, 500 RE, 2.5 ug, 30 mg, 120 ug, 15 mg. 12-14: 44.2 kg, 2040 kcal, 62 g, 600 RE, 2.5 ug, 30 mg, 150 ug, 15 mg. 14-16: 51.5 kg, 2135 kcal, 69 g, 550 RE, 2.5 ug, 20 mg, 150 ug, 15 mg. 16-19: 54.6 kg, 2150 kcal, 66 g, 500 RE, 2.5 ug, 20 mg, 150 ug, 15 mg."),
    ("Table 3: Recommended daily allowances - adults, pregnancy, lactation",
     "TABLE 3 - RDA, adults: Men, moderately active, average 25 years: 55.0 kg, 2550 kcal, protein 0.57 g/kg, 750 RE vitamin A, 2.5 ug vitamin D, 20 mg iron, 150 ug iodine, 15 mg zinc. Women moderately active, childbearing age: 46.0 kg, 2160 kcal, protein 0.52 g/kg, 750 RE, 2.5 ug, 30 mg iron, 150 ug iodine, 20 mg zinc. Pregnant women: +350 kcal, +10 g protein, 750 RE, 10.0 ug vitamin D, 40 mg iron, 200 ug iodine, 20 mg zinc. Lactating women: +350 kcal, +26 g protein, 1200 RE, 10.0 ug vitamin D, 30 mg iron, 200 ug iodine, 25 mg zinc."),
    ("Weaning foods: background",
     "WEANING AND SUPPLEMENTARY FOODS BACKGROUND: Protein energy malnutrition is widely prevalent (56%) among children in Pakistan, due to inadequate food supplies, illiteracy, poverty, lack of clean drinking water and sanitation, and poor weaning and feeding practices. Children also suffer from vitamin A, iodine and iron deficiencies. The best time to introduce solid food is at about 4-6 months, but many Pakistani mothers delay until 1 to 1.5 years. Mothers should continue breastfeeding up to 2 years. The book formulated low-cost, protein- and energy-rich weaning and supplementary mixes from locally available plant protein sources for infants about 6 months to 1 year and children 2 to 6 years."),
    ("Traditional foods: background",
     "TRADITIONAL FOODS BACKGROUND: 70-80% of the population eat traditional dishes as part of their daily diets. The book determined the nutrient composition of 17 popular traditional dishes: chapati, daal masoor curry, alu ghosht, kalool (kidney bean curry), kofta, pulao ghosht, shami kabab, chapal kabab, chicken curry, haleem, machli (fried fish), sajji (roasted meat), biryani, halwa suji, zarda, kheer and halwa gajjar. Nutrient data for dishes cover energy, moisture, protein, fat, carbohydrate, fibre, ash, calcium, iron and vitamin C per 100 g edible portion; ingredients and methods are given in appendices 1-17."),
]


# --------------------------------------------------------------------------------------
# 2. BUILD CHUNKS
# --------------------------------------------------------------------------------------
def _num(s):
    s = s.strip()
    return None if s in ("-", "") else float(s)


def fmt(v):
    return f"{v:g}"


def load_foods():
    foods, cat = {}, None
    for line in PROX_TEXT.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            cat = line[1:].strip()
            continue
        p = line.split("|")
        sr = int(p[0])
        f = {"sr": sr, "cat": cat, "name": p[1], "urdu": p[2], "sci": p[3]}
        for (k, _, _), v in zip(PROX_FIELDS, p[4:11]):
            f[k] = _num(v)
        foods[sr] = f
    for line in MIN_TEXT.strip().splitlines():
        p = line.strip().split("|")
        sr = int(p[0])
        for (k, _, _), v in zip(MIN_FIELDS, p[1:13]):
            foods[sr][k] = _num(v)
    return foods


def food_text(f):
    head = f"Food Sr. No. {f['sr']} | {f['name']}"
    if f["urdu"]:
        head += f" | Urdu name: {f['urdu']}"
    if f["sci"]:
        head += f" | Scientific name: {f['sci']}"
    head += f" | Food group: {f['cat']}"
    vals, missing = [], []
    for key, label, unit in ALL_FIELDS:
        v = f[key]
        if v is None:
            missing.append(label)
        else:
            vals.append(f"{label} {fmt(v)} {unit}")
    t = head + ". Composition per 100 g edible portion: " + "; ".join(vals) + "."
    if missing:
        t += " Not reported in the table: " + ", ".join(missing) + "."
    for (sr, key), note in QUIRKS.items():
        if sr == f["sr"]:
            label = next(l for k, l, _ in ALL_FIELDS if k == key)
            t += f" NOTE: {label} {note}."
    return t


def rank_docs(foods):
    docs, fl = [], list(foods.values())
    cats = []
    for f in fl:
        if f["cat"] not in cats:
            cats.append(f["cat"])
    cat_keys = {"energy", "protein", "fat", "carb", "fibre", "calcium", "iron", "zinc", "vitc", "bcarotene", "vita", "cholesterol"}

    def line(items, key):
        out = []
        for i, f in enumerate(items, 1):
            star = "*" if (f["sr"], key) in QUIRKS else ""
            out.append(f"{i}. {f['name']} (Sr {f['sr']}) {fmt(f[key])}{star}")
        s = "; ".join(out)
        return s + (" (* flagged as a probable misprint in the source)" if "*" in s else "")

    for key, label, unit in ALL_FIELDS:
        if key in ("moisture", "ash"):
            continue
        have = [f for f in fl if f[key] is not None and f[key] > 0]
        top = sorted(have, key=lambda f: -f[key])[:15]
        docs.append({"label": f"Ranking: highest {label}", "names": [],
                     "text": f"RANKING - foods HIGHEST in {label} ({unit} per 100 g edible portion), whole table, top 15: {line(top, key)}."})
        if key in cat_keys:
            for c in cats:
                hc = sorted([f for f in have if f["cat"] == c], key=lambda f: -f[key])[:5]
                if len(hc) >= 2:
                    docs.append({"label": f"Ranking: highest {label} in {c}", "names": [],
                                 "text": f"RANKING - foods HIGHEST in {label} ({unit} per 100 g) within the group {c}, top {len(hc)}: {line(hc, key)}."})
    low = sorted([f for f in fl if f["energy"] is not None], key=lambda f: f["energy"])[:15]
    docs.append({"label": "Ranking: lowest energy", "names": [],
                 "text": f"RANKING - foods LOWEST in energy / calories (kcal per 100 g), whole table, 15 lowest: {line(low, 'energy')}."})
    return docs


def _names_for(f):
    names = set()
    en = f["name"].lower()
    base = re.sub(r"\(.*?\)", "", en).strip()
    names.add(base)
    names.update(x.strip() for x in re.findall(r"\((.*?)\)", en))
    for u in re.split(r"[/,]", f["urdu"].lower()):
        names.add(u.strip())
    return [n for n in names if len(n) >= 3 and n not in ("raw", "cooked")]


def build_docs():
    foods = load_foods()
    docs = []
    for f in foods.values():
        docs.append({"label": f"Food #{f['sr']} {f['name']}" + (f" ({f['urdu']})" if f["urdu"] else ""),
                     "text": food_text(f), "names": _names_for(f)})
        if f["urdu"] and f["urdu"].lower() in f["name"].lower():
            docs[-1]["label"] = f"Food #{f['sr']} {f['name']}"
    # category summaries
    cats = {}
    for f in foods.values():
        cats.setdefault(f["cat"], []).append(f)
    for c, items in cats.items():
        lst = "; ".join(f"{f['name']} (Sr {f['sr']}, {fmt(f['energy'])} kcal)" for f in items)
        docs.append({"label": f"Food group: {c}", "names": [],
                     "text": f"FOOD GROUP LIST - {c} in the table has {len(items)} foods (Sr. No. {items[0]['sr']} to {items[-1]['sr']}): {lst}."})
    docs += rank_docs(foods)
    for no, name, vals, ing, method in TRAD:
        nutr = "; ".join(f"{l} {fmt(v)}" for l, v in zip(TRAD_FIELDS, vals))
        base = re.sub(r"\(.*?\)", "", name).strip().lower()
        paren = [x.strip().lower() for x in re.findall(r"\((.*?)\)", name)]
        docs.append({"label": f"Traditional dish #{no} {name}",
                     "names": [n for n in [base] + paren if len(n) >= 3],
                     "text": f"TRADITIONAL DISH #{no}: {name}. Nutrient composition per 100 g edible portion (as printed in the book): {nutr}. "
                             f"Ingredients (Appendix-{no}): {ing} Method of preparation: {method}"})
    for name, ing, method, v in WEANING:
        e, p, fat, ca, ph, fe = v
        docs.append({"label": f"Weaning/supplementary: {name}",
                     "names": [re.sub(r"\(.*?\)", "", name).strip().lower()] if "Recipe" not in name else [],
                     "text": f"WEANING / SUPPLEMENTARY FOOD: {name}. Ingredients: {ing} Method: {method} "
                             f"Nutrient composition per 100 g edible portion: Energy {e} kcal; Protein {p} g; Fat/Oil {fat} g; Calcium {ca} mg; Phosphorus {ph} mg; Iron {fe} mg."})
    for label, text in GENERAL_DOCS:
        docs.append({"label": label, "text": text, "names": []})
    return docs


# --------------------------------------------------------------------------------------
# 3. INDEX (built on startup in a background thread so the web server answers /health at once)
# --------------------------------------------------------------------------------------
STATE = {"ready": False, "error": None, "docs": [], "index": None, "embedder": None, "faiss": None, "time": None}
_lock = threading.Lock()


def build():
    t0 = time.time()
    try:
        import faiss
        from fastembed import TextEmbedding

        docs = build_docs()
        embedder = TextEmbedding(model_name=EMBED_MODEL)
        vecs = np.array(list(embedder.embed([d["text"] for d in docs], batch_size=8)), dtype="float32")
        faiss.normalize_L2(vecs)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        STATE.update(docs=docs, index=index, embedder=embedder, faiss=faiss, ready=True, time=round(time.time() - t0, 1))
        print(f"[startup] indexed {len(docs)} chunks in {STATE['time']}s", flush=True)
    except Exception as e:  # noqa
        STATE["error"] = f"{type(e).__name__}: {e}"
        print("[startup] FAILED:", STATE["error"], flush=True)


def wait_ready(timeout=600):
    """Block until the index is built (handy in Colab / notebooks)."""
    t0 = time.time()
    while not STATE["ready"] and not STATE["error"] and time.time() - t0 < timeout:
        time.sleep(1)
    if STATE["error"]:
        raise RuntimeError(STATE["error"])
    return STATE["ready"]


def retrieve(query, k=TOP_K):
    docs, index, emb, faiss = STATE["docs"], STATE["index"], STATE["embedder"], STATE["faiss"]
    with _lock:
        qv = np.array(list(emb.query_embed([query])), dtype="float32")
        faiss.normalize_L2(qv)
        _, ids = index.search(qv, k)
    picked = [int(i) for i in ids[0] if i >= 0]
    # keyword safety-net: foods whose name appears in the question are always included
    ql = query.lower()
    forced = []
    for i, d in enumerate(docs):
        best = 0
        for n in d["names"]:
            if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", ql):
                best = max(best, len(n))
        if best:
            forced.append((best, i))
    forced = [i for _, i in sorted(forced, key=lambda x: -x[0])[:8]]
    out = []
    for i in forced + picked:
        if i not in out:
            out.append(i)
    return [docs[i] for i in out[: k + 4]]


# --------------------------------------------------------------------------------------
# 4. LLM (Groq)
# --------------------------------------------------------------------------------------
SYSTEM = """You are a nutrition assistant for the book "Food Composition Table for Pakistan (Revised 2001)".
Answer ONLY from the CONTEXT passages provided with each question. Never invent values or use outside nutrient data.
Rules:
- Food values are per 100 g edible portion unless the context says otherwise. Always state units.
- You may do arithmetic: scale to a portion (value x grams / 100), add up meals, compare foods, rank from the ranking passages.
  Show the short working for any calculation.
- '-' or "not reported" means the table has no value; it does not mean zero.
- Report numbers as printed. If the context flags a value as a probable misprint, say so briefly.
- Name the foods you used with their Sr. No. (e.g. "Lentil raw, Sr 32").
- If the answer is not in the context, say the table does not contain it and mention the closest entries you do have.
- Be brief and clear. Use plain text with short "-" bullets. No markdown tables or headings.
- Reply in the language the user writes in (English, Urdu or Roman Urdu).
- For questions about illness or treatment, add one short line to consult a doctor or dietitian."""


def ask(question, history=None):
    """Main RAG function. Returns {'answer': str, 'sources': [labels]}."""
    question = (question or "").strip()
    if not question:
        return {"answer": "Please type a question.", "sources": []}
    if STATE["error"]:
        return {"answer": f"Startup error: {STATE['error']}", "sources": []}
    if not STATE["ready"]:
        return {"answer": "The knowledge base is still being built (about 30-60 seconds after start). Please try again shortly.", "sources": []}
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return {"answer": "GROQ_API_KEY is not set. Add it as an environment variable and restart.", "sources": []}

    hist = [{"role": m["role"], "content": str(m["content"])[:1500]}
            for m in (history or []) if m.get("role") in ("user", "assistant") and m.get("content")][-6:]
    prev_user = [m["content"] for m in hist if m["role"] == "user"]
    rq = question if (len(question.split()) >= 6 or not prev_user) else prev_user[-1] + " " + question
    hits = retrieve(rq)
    context = "\n\n".join(f"[{i + 1}] {d['text']}" for i, d in enumerate(hits))
    messages = [{"role": "system", "content": SYSTEM}] + hist + \
               [{"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}]
    try:
        from groq import Groq
        r = Groq(api_key=key).chat.completions.create(model=GROQ_MODEL, messages=messages, temperature=0.2, max_tokens=900)
        answer = r.choices[0].message.content.strip()
    except Exception as e:  # noqa
        msg = str(e)
        if "429" in msg or "rate" in msg.lower():
            answer = "The Groq free-tier rate limit was reached. Please wait a minute and try again."
        elif "401" in msg or "invalid api key" in msg.lower():
            answer = "Groq rejected the API key. Please check GROQ_API_KEY."
        else:
            answer = f"LLM error: {msg[:200]}"
    return {"answer": answer, "sources": [d["label"] for d in hits[:6]]}


# --------------------------------------------------------------------------------------
# 5. WEB APP
# --------------------------------------------------------------------------------------
app = Flask(__name__)

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pakistan Food Composition Chatbot</title>
<style>
:root{--bg:#f6f7f4;--card:#fff;--tx:#1d2a1f;--mut:#667;--ac:#1f7a4d;--ub:#dff3e7;--bd:#dde3dc}
@media(prefers-color-scheme:dark){:root{--bg:#131a15;--card:#1c261e;--tx:#e8efe9;--mut:#9aa8a0;--ac:#3fb67a;--ub:#24402f;--bd:#2c3b30}}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--tx);display:flex;flex-direction:column;height:100vh}
header{padding:14px 18px;border-bottom:1px solid var(--bd);background:var(--card)}
h1{font-size:18px;margin:0}#status{font-size:13px;color:var(--mut)}
#chat{flex:1;overflow:auto;padding:16px;max-width:820px;width:100%;margin:0 auto}
.m{margin:10px 0;padding:10px 14px;border-radius:12px;white-space:pre-wrap;max-width:92%}
.u{background:var(--ub);margin-left:auto}.b{background:var(--card);border:1px solid var(--bd)}
.s{font-size:12px;color:var(--mut);margin-top:6px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.chip{border:1px solid var(--bd);background:var(--card);color:var(--tx);border-radius:16px;padding:6px 12px;cursor:pointer;font-size:14px}
form{display:flex;gap:8px;padding:12px;max-width:820px;width:100%;margin:0 auto}
input{flex:1;padding:12px;border-radius:10px;border:1px solid var(--bd);background:var(--card);color:var(--tx);font-size:16px}
button.send{background:var(--ac);color:#fff;border:0;border-radius:10px;padding:0 18px;font-size:16px;cursor:pointer}
button:disabled{opacity:.5}
</style></head><body>
<header><h1>🥗 Pakistan Food Composition Table – Q&amp;A</h1><div id="status">Checking…</div></header>
<div id="chat"><div class="m b">Ask me about the nutrients in Pakistani foods, traditional dishes and weaning foods (values per 100 g from the 2001 table). English, Urdu or Roman Urdu.
<div class="chips" id="chips"></div></div></div>
<form id="f"><input id="q" placeholder="e.g. Which vegetable has the most iron?" autocomplete="off"><button class="send" id="go" disabled>Send</button></form>
<script>
const chat=document.getElementById('chat'),q=document.getElementById('q'),go=document.getElementById('go'),st=document.getElementById('status');
let hist=[];
const ex=["How much protein is in 100 g of lentils (masur)?","Which fruit has the most vitamin C?","Compare chapati and parata","Calories in haleem and biryani","Best iron-rich foods for a pregnant woman?","Dahi mein kitna calcium hai?"];
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const rich=s=>esc(s).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>');
function add(cls,html){const d=document.createElement('div');d.className='m '+cls;d.innerHTML=html;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d}
ex.forEach(t=>{const b=document.createElement('button');b.type='button';b.className='chip';b.textContent=t;b.onclick=()=>{q.value=t;send()};document.getElementById('chips').appendChild(b)});
async function send(e){if(e)e.preventDefault();const t=q.value.trim();if(!t||go.disabled)return;q.value='';add('u',esc(t));const w=add('b','Thinking…');go.disabled=true;
try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:t,history:hist.slice(-6)})});const j=await r.json();
w.innerHTML=rich(j.answer)+(j.sources&&j.sources.length?'<div class="s">Sources: '+esc(j.sources.join(' · '))+'</div>':'');
hist.push({role:'user',content:t},{role:'assistant',content:j.answer})}catch(err){w.textContent='Network error. Please try again.'}
go.disabled=false;q.focus()}
document.getElementById('f').addEventListener('submit',send);
async function poll(){try{const j=await (await fetch('/health')).json();
if(j.ready){st.textContent='Ready · '+j.chunks+' chunks indexed · model '+j.model;go.disabled=false;return}
st.textContent=j.error?('Error: '+j.error):'Building the search index… (30–60 s after a cold start)'}catch(e){st.textContent='Waking up the server…'}
setTimeout(poll,2000)}
poll();
</script></body></html>"""


@app.route("/")
def home():
    return Response(PAGE, mimetype="text/html")


@app.route("/health")
def health():
    return jsonify(ready=STATE["ready"], error=STATE["error"], chunks=len(STATE["docs"]), model=GROQ_MODEL)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    return jsonify(ask(data.get("message", ""), data.get("history")))


# Build the index at startup (works for gunicorn, `python app.py` and `import app` in Colab)
threading.Thread(target=build, daemon=True).start()

if __name__ == "__main__":
    if "--cli" in sys.argv:
        wait_ready()
        print("Ask about Pakistani foods (Ctrl+C to quit).")
        h = []
        while True:
            try:
                q_ = input("\nYou: ")
            except (EOFError, KeyboardInterrupt):
                break
            r = ask(q_, h)
            print("\nBot:", r["answer"])
            h += [{"role": "user", "content": q_}, {"role": "assistant", "content": r["answer"]}]
    else:
        app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
