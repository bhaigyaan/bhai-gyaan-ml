"""Bhai Gyaan ML: beginner notebooks, one per reel (ML #1 to ML #19).
Style: very small steps, tiny data you can read, Hinglish explanations, simple code, "Try karo" at the end.
Run:  python build_beginner_notebooks.py <repo_dir>      (writes <repo_dir>/notebooks/*.ipynb)
"""
import sys
from pathlib import Path
import nbformat as nbf

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'repo') / 'notebooks'
OUT.mkdir(parents=True, exist_ok=True)


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}, 'colab': {'provenance': []}}
    for kind, src in cells:
        src = src.strip('\n')
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == 'md' else nbf.v4.new_code_cell(src))
    nbf.write(nb, OUT / f'{name}.ipynb')


def head(n, title, story, learn):
    return ('md', f"""# ML #{n} · {title}
**Bhai Gyaan ☕ · Day {n} / 70** · reel ka code wala notebook

**Reel mein kya tha:** {story}

**Is notebook mein seekhega:**
{learn}

> **Kaise chalayein:** Google Colab pe khol, phir upar menu se `Runtime → Run all`. Ya har cell pe `Shift + Enter` daba ke ek-ek karke chala.
> Koi file download nahi karni, saara data notebook ke andar hi hai.""")


END = ('md', """---
### Yaad rakh 🧠
{0}

Code samajh nahi aaya? Reel pe comment kar, Bhai samjha dega. **Kal ka episode:** {1}""")

# ═══════════════════════════════ ML #1 ═══════════════════════════════
build('ML01_What_is_ML_Spam_Filter', [
head(1, 'What is Machine Learning? · Spam filter',
     'Rule likha "agar mail mein *lottery* hai toh spam". Spammer ne likha *L0ttery*, rule fail. Machine Learning mein computer rule khud seekhta hai, examples dekh ke.',
     '- Pehle haath se rule banana (purana tareeka)\n- Phir computer ko examples dikha ke khud seekhne dena (Machine Learning)\n- Dekhna ki naye, tedhe-medhe spam pe kaun jeetta hai'),
('md', "## Step 1: Tools import kar\nYe libraries Colab mein pehle se hoti hain."),
('code', """import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB"""),
('md', "## Step 2: Thode se messages\nHar message ke saath uska jawab bhi hai: `spam` ya `ham` (ham = normal mail)."),
('code', """data = [
    ("You won a lottery, claim your prize now", "spam"),
    ("Free gift card, click this link", "spam"),
    ("Congratulations, you won cash prize", "spam"),
    ("Claim free money now, limited offer", "spam"),
    ("Hot offer just for you, click now", "spam"),
    ("Beta khana khaya? Call kar", "ham"),
    ("Meeting kal 10 baje hai", "ham"),
    ("Notes bhej de yaar, exam hai", "ham"),
    ("Mummy ne doodh mangwaya hai", "ham"),
    ("Train 6 baje ki hai, station aa ja", "ham"),
]
df = pd.DataFrame(data, columns=["message", "label"])
df"""),
('md', "## Step 3: Purana tareeka, haath ka rule\nHum khud rule likhte hain: *lottery* ya *prize* dikha toh spam."),
('code', """def rule_filter(message):
    words = message.lower()
    if "lottery" in words or "prize" in words:
        return "spam"
    return "ham"

print(rule_filter("You won a lottery"))     # pakda gaya
print(rule_filter("You won a L0ttery"))     # zero laga diya, rule fail!"""),
('md', "Dekha? Spammer ne `o` ki jagah `0` likha aur rule andha ho gaya. Har naye trick ke liye naya rule likhega kya?"),
('md', "## Step 4: Machine Learning wala tareeka\nComputer words ko gin-ta hai (**CountVectorizer**), phir examples se seekhta hai ki kaunse words spam mein zyada aate hain (**Naive Bayes**)."),
('code', """vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["message"])   # words -> numbers
y = df["label"]                               # sahi jawab

model = MultinomialNB()
model.fit(X, y)                               # yahan seekhna hota hai
print("Model ne seekh liya ✅")"""),
('md', "## Step 5: Naye messages pe test kar\nIn messages ko model ne kabhi nahi dekha."),
('code', """new_messages = [
    "You won a L0ttery, claim free cash now",
    "Click now for your free gift",
    "Kal exam hai, notes bhej",
    "Beta call kar, khana ready hai",
]
predictions = model.predict(vectorizer.transform(new_messages))
for msg, p in zip(new_messages, predictions):
    print(f"{p:5} <- {msg}")"""),
('md', "`L0ttery` wala word model ne kabhi nahi dekha, phir bhi baaki words (*won, claim, free, cash*) dekh ke usne spam pakad liya. **Yahi hai Machine Learning:** rule hum nahi likhte, data se seekha jaata hai."),
('md', """## Try karo 💪
1. `data` mein 2 naye spam aur 2 naye ham messages daal, phir Step 4 aur 5 dobara chala.
2. `new_messages` mein apna khud ka message likh ke dekh, model kya bolta hai."""),
('md', END[1].format('ML = computer ko rules nahi, **examples** do. Wo khud pattern seekhta hai.', 'AI vs ML vs Deep Learning')),
])

# ═══════════════════════════════ ML #2 ═══════════════════════════════
build('ML02_AI_vs_ML_vs_DL', [
head(2, 'AI vs ML vs Deep Learning',
     'AI ek bada chhaata hai. Uske neeche ML (data se seekhna, jaise Netflix). ML ke andar Deep Learning (neural network, layer ke upar layer, jaise ChatGPT).',
     '- Ek hi sawaal teen tareeke se: **AI rule**, **ML model**, **Deep Learning neural network**\n- Sawaal: *kya is user ko Korean drama pasand aayega?* (Netflix wala example)'),
('md', "## Step 1: Import"),
('code', """import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier"""),
('md', "## Step 2: Data: users ne kya dekha\n- `korean_dekhe`: pichhle hafte kitne Korean drama dekhe\n- `romance_dekhe`: kitni romantic movies dekhi\n- `pasand`: naya Korean drama pasand aaya? (1 = haan, 0 = nahi)"),
('code', """df = pd.DataFrame({
    "korean_dekhe":  [3, 0, 5, 1, 0, 4, 2, 0, 6, 1, 3, 0],
    "romance_dekhe": [2, 0, 4, 3, 1, 1, 2, 0, 5, 0, 0, 4],
    "pasand":        [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0],
})
df"""),
('md', "## Step 3: AI (purana style): haath ka rule\nAI ka matlab bas *machine jo smart kaam kare*. Ek simple if-else bhi AI hai."),
('code', """def ai_rule(korean, romance):
    return 1 if korean >= 2 else 0     # rule humne socha

df["ai_guess"] = [ai_rule(k, r) for k, r in zip(df.korean_dekhe, df.romance_dekhe)]
print("AI rule sahi kitne:", (df.ai_guess == df.pasand).sum(), "/", len(df))"""),
('md', "## Step 4: ML: data se rule khud seekh\n**Decision Tree** data dekh ke khud sawaal banata hai (\"korean > 1?\")."),
('code', """X = df[["korean_dekhe", "romance_dekhe"]]
y = df["pasand"]

ml_model = DecisionTreeClassifier(max_depth=2, random_state=0)
ml_model.fit(X, y)
print("ML model sahi kitne:", (ml_model.predict(X) == y).sum(), "/", len(df))"""),
('md', "## Step 5: Deep Learning: chhota sa neural network\nDeep Learning bhi ML hi hai, bas andar **neurons ki layers** hoti hain. Yahan 2 layers, 8-8 neurons."),
('code', """dl_model = MLPClassifier(hidden_layer_sizes=(8, 8), max_iter=3000, random_state=0)
dl_model.fit(X, y)
print("Neural network sahi kitne:", (dl_model.predict(X) == y).sum(), "/", len(df))"""),
('md', "## Step 6: Naye user pe teeno se poochh"),
('code', """naya_user = pd.DataFrame({"korean_dekhe": [3], "romance_dekhe": [1]})
print("AI rule     :", ai_rule(3, 1))
print("ML model    :", ml_model.predict(naya_user)[0])
print("Deep Learning:", dl_model.predict(naya_user)[0])"""),
('md', """**Farak samajh:**
| | Kaun rule banata hai? | Example |
|---|---|---|
| **AI** | koi bhi tareeka jo smart lage (rule bhi) | if-else chess bot |
| **ML** | computer, data se | Netflix recommendation |
| **Deep Learning** | computer, neural network se (bahut saara data chahiye) | ChatGPT, face unlock |

Chhote data pe Deep Learning ka koi faayda nahi. Wo tab chamakta hai jab lakhon examples hon."""),
('md', """## Try karo 💪
1. `ai_rule` ko badal ke `korean >= 3` kar, score kya hua?
2. `naya_user` mein `korean_dekhe = 0` daal ke dekh."""),
('md', END[1].format('AI ⊃ ML ⊃ Deep Learning. Har Deep Learning ML hai, har ML AI hai. Ulta nahi.', 'Supervised Learning')),
])

# ═══════════════════════════════ ML #3 ═══════════════════════════════
build('ML03_Supervised_Learning', [
head(3, 'Supervised Learning · answer key ke saath padhai',
     'Supervised = computer ko sawaal bhi do aur sahi jawab (label) bhi. Jawab number ho toh **Regression** (ghar ka daam), category ho toh **Classification** (spam / not spam).',
     '- Regression: ghar ka size dekh ke daam batana\n- Classification: mail dekh ke spam ya not spam batana'),
('md', "## Step 1: Import"),
('code', """import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression"""),
('md', "## Part A: Regression (jawab = number)\n### Step 2: Gharon ka data\nSize (square feet) aur uska daam (lakh rupaye). Daam = **label**, answer key."),
('code', """ghar = pd.DataFrame({
    "size_sqft":  [400, 500, 650, 800, 900, 1100, 1300, 1500],
    "daam_lakh":  [30,  38,  48,  60,  66,  80,   95,  110],
})
ghar"""),
('code', """plt.scatter(ghar.size_sqft, ghar.daam_lakh)
plt.xlabel("Size (sq ft)"); plt.ylabel("Daam (lakh)"); plt.title("Bada ghar = zyada daam")
plt.show()"""),
('md', "### Step 3: Model ko answer key ke saath padha"),
('code', """reg = LinearRegression()
reg.fit(ghar[["size_sqft"]], ghar["daam_lakh"])

naya = pd.DataFrame({"size_sqft": [1000]})
print("1000 sq ft ka andaza:", round(reg.predict(naya)[0], 1), "lakh")"""),
('md', "## Part B: Classification (jawab = category)\n### Step 4: Mails ka data\nDo simple numbers: mail mein kitne *offer/free* jaise words hain, aur kitne links hain."),
('code', """mail = pd.DataFrame({
    "offer_words": [5, 4, 6, 0, 1, 0, 7, 1, 0, 5],
    "links":       [3, 2, 4, 0, 0, 1, 5, 0, 0, 3],
    "label":       ["spam", "spam", "spam", "not spam", "not spam", "not spam", "spam", "not spam", "not spam", "spam"],
})
mail"""),
('code', """clf = LogisticRegression()
clf.fit(mail[["offer_words", "links"]], mail["label"])

naye_mail = pd.DataFrame({"offer_words": [6, 0], "links": [3, 0]})
print(clf.predict(naye_mail))   # pehla 'hot offer' type, doosra 'beta khana khaya?'"""),
('md', """**Dono mein common kya hai?** Har example ke saath **sahi jawab (label)** diya tha. Isliye *supervised*.
- Number nikla (daam) → **Regression**
- Category nikli (spam / not spam) → **Classification**"""),
('md', """## Try karo 💪
1. `naya` mein 2000 sq ft daal ke daam dekh.
2. Ek mail bana jisme `offer_words = 2, links = 1`, model kya bolta hai?"""),
('md', END[1].format('Supervised = input + label. Label number ho toh Regression, category ho toh Classification.', 'Unsupervised Learning')),
])

# ═══════════════════════════════ ML #4 ═══════════════════════════════
build('ML04_Unsupervised_Customer_Groups', [
head(4, 'Unsupervised Learning · supermarket ke customer groups',
     'Kisi customer ke maathe pe nahi likha ki wo kaun hai. Computer sirf bill dekhta hai aur jo log ek jaisa kharidte hain unko ek group mein daal deta hai: subah wali aunty log, raat ke hostel wale, weekend party wale. **Label koi nahi, phir bhi pattern.**',
     '- Bina label wala data\n- **K-Means** se 3 group banana\n- Groups ko baad mein naam dena (naam hum dete hain, computer nahi)'),
('md', "## Step 1: Import"),
('code', """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans"""),
('md', "## Step 2: Customers ka data\nSirf do cheezein: dukaan pe **kitne baje aaya** aur **kitne ka bill** bana. Koi label nahi!"),
('code', """np.random.seed(1)
aunty  = np.column_stack([np.random.normal(8, 1, 15),  np.random.normal(300, 60, 15)])   # subah, chhota bill
hostel = np.column_stack([np.random.normal(23, 1, 15), np.random.normal(250, 50, 15)])   # raat, Maggi-chips
party  = np.column_stack([np.random.normal(19, 1, 15), np.random.normal(1500, 200, 15)]) # shaam, bada bill

customers = pd.DataFrame(np.vstack([aunty, hostel, party]), columns=["time_baje", "bill_rupaye"]).round(0)
customers.head(8)"""),
('code', """plt.scatter(customers.time_baje, customers.bill_rupaye, color="gray")
plt.xlabel("Kitne baje aaya"); plt.ylabel("Bill (₹)"); plt.title("Computer ko bas ye dikhta hai")
plt.show()"""),
('md', "## Step 3: K-Means se groups bana\nHum bolte hain *3 group bana*. Baaki wo khud dekhta hai ki kaun kiske paas hai."),
('code', """kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
customers["group"] = kmeans.fit_predict(customers[["time_baje", "bill_rupaye"]])
customers.sample(8, random_state=2)"""),
('code', """plt.scatter(customers.time_baje, customers.bill_rupaye, c=customers.group, cmap="viridis")
plt.xlabel("Kitne baje aaya"); plt.ylabel("Bill (₹)"); plt.title("3 group khud ban gaye")
plt.show()"""),
('md', "## Step 4: Har group ka average dekh, phir naam de"),
('code', """customers.groupby("group")[["time_baje", "bill_rupaye"]].mean().round(0)"""),
('md', """Ab **hum** naam dete hain: subah + chhota bill = *aunty log*, raat + chhota bill = *hostel wale*, shaam + bada bill = *party wale*.
Supermarket har group ko alag offer bhejega. Isko kehte hain **Customer Segmentation**.

> Dhyan de: K-Means ka scale ka khayal. Yahan bill hazaron mein hai aur time 24 tak, isliye group zyada bill se bante hain. Real kaam mein pehle `StandardScaler` lagate hain."""),
('md', """## Try karo 💪
1. `n_clusters=2` kar ke dekh, kaunse do group mil gaye?
2. Ek naya customer bana: raat 22 baje, ₹1400 bill. `kmeans.predict([[22, 1400]])` chala, kis group mein gaya?"""),
('md', END[1].format('Unsupervised = label nahi, phir bhi data mein group ya pattern dhoondhna.', 'Reinforcement Learning')),
])

# ═══════════════════════════════ ML #5 ═══════════════════════════════
build('ML05_Reinforcement_Learning_Car', [
head(5, 'Reinforcement Learning · gaadi khud chalna seekhti hai',
     'Koi answer key nahi. Gaadi (agent) sadak (environment) pe action leti hai. Sahi gayi toh reward (+), thoka toh penalty (−). Lakhon baar try karke seekhti hai.',
     '- Ek chhoti si sadak banana (6 dabbe)\n- Gaadi ko **trial and error** se ghar pahunchna sikhana (Q-learning)\n- Dekhna ki reward se dimaag kaise banta hai'),
('md', "## Step 1: Sadak bana\n```\n[0] [1] [2] [3] [4] [5=GHAR 🏠]\n```\nGaadi dabba 0 pe hai. Har step pe do action: `0 = peeche`, `1 = aage`.\n- Ghar pahuncha: **+10**\n- Har step: **−1** (petrol jalta hai)\n- Dabba 0 se peeche gaya: deewar se thoka, **−10**"),
('code', """import numpy as np
np.random.seed(0)

N = 6          # dabbe
GHAR = 5

def step(position, action):
    if action == 1:                 # aage
        position += 1
    else:                           # peeche
        position -= 1
    if position < 0:                # deewar!
        return 0, -10, False
    if position == GHAR:
        return position, +10, True
    return position, -1, False"""),
('md', "## Step 2: Gaadi ka dimaag: Q-table\nHar dabbe pe har action ka ek score. Shuru mein sab zero, gaadi kuch nahi jaanti."),
('code', """Q = np.zeros((N, 2))   # rows = dabba, columns = [peeche, aage]
Q"""),
('md', "## Step 3: 200 baar try kar (trial and error)\nKabhi random action (naya try), kabhi jo best laga. Har baar reward dekh ke score update."),
('code', """alpha, gamma, explore = 0.5, 0.9, 0.3

for episode in range(200):
    pos, done = 0, False
    while not done:
        if np.random.rand() < explore:
            action = np.random.randint(2)          # kuch naya try
        else:
            action = int(np.argmax(Q[pos]))        # jo best laga
        new_pos, reward, done = step(pos, action)
        # score update: reward + aage ka best
        Q[pos, action] += alpha * (reward + gamma * Q[new_pos].max() * (not done) - Q[pos, action])
        pos = new_pos

Q.round(1)"""),
('md', "Har row mein `aage` wala score bada ho gaya. Kisi ne bataya nahi, gaadi ne khud reward dekh ke seekha."),
('md', "## Step 4: Ab seekhi hui gaadi chala"),
('code', """pos, path = 0, [0]
while pos != GHAR:
    action = int(np.argmax(Q[pos]))
    pos, _, _ = step(pos, action)
    path.append(pos)
print("Raasta:", " -> ".join(map(str, path)), "🏠")"""),
('md', """## Try karo 💪
1. Loop `200` ki jagah `5` baar chala (Step 2 se dobara). Q-table kaisa dikhta hai?
2. Har step ka reward `-1` ki jagah `0` kar, kya badla?"""),
('md', END[1].format('Reinforcement Learning = action → reward/penalty → behtar action. Answer key nahi, sirf trial and error.', 'Data, Features aur Labels')),
])

# ═══════════════════════════════ ML #6 ═══════════════════════════════
build('ML06_Data_Features_Labels', [
head(6, 'Data, Features aur Labels · Bandra vs Virar',
     'Same size ke do ghar: ek ₹40 lakh, ek ₹4 crore. Farak size mein nahi, **location** mein hai. Size, kamre, location = **features**. Price = **label**. Table mein har row ek example, har column ek feature.',
     '- Table mein features aur label pehchanna\n- `X` (features) aur `y` (label) alag karna\n- Dekhna ki ek feature pe atakna kyun galat hai'),
('md', "## Step 1: Gharon ki table"),
('code', """import pandas as pd
from sklearn.linear_model import LinearRegression

ghar = pd.DataFrame({
    "size_sqft":  [600, 600, 900, 900, 1200, 1200, 750, 1000],
    "kamre":      [1,   1,   2,   2,   3,    3,    2,   2],
    "bandra":     [0,   1,   0,   1,   0,    1,    0,   1],   # 1 = Bandra, 0 = Virar
    "price_lakh": [40,  400, 60,  420, 80,   440,  50,  430],
})
ghar"""),
('md', "**Row** (leti hui) = ek ghar = ek example. **Column** (khada) = ek feature. Aakhri column `price_lakh` = **label**, jo model ko nikalna hai."),
('md', "## Step 2: Features aur label alag kar"),
('code', """X = ghar[["size_sqft", "kamre", "bandra"]]   # features: andar jaata hai
y = ghar["price_lakh"]                         # label: bahar aana chahiye
print("Features ka shape:", X.shape)   # (examples, features)
print("Label ka shape:   ", y.shape)"""),
('md', "## Step 3: Sirf size wala model (galti)"),
('code', """sirf_size = LinearRegression().fit(ghar[["size_sqft"]], y)
test = pd.DataFrame({"size_sqft": [600]})
print("600 sq ft, sirf size dekh ke:", round(sirf_size.predict(test)[0]), "lakh  (Virar ho ya Bandra, same!)")"""),
('md', "## Step 4: Saare features wala model"),
('code', """sab = LinearRegression().fit(X, y)
test = pd.DataFrame({"size_sqft": [600, 600], "kamre": [1, 1], "bandra": [0, 1]})
for loc, p in zip(["Virar", "Bandra"], sab.predict(test)):
    print(f"600 sq ft, {loc}: {round(p)} lakh")"""),
('md', "Location feature daalte hi model ne farak pakad liya. **Ek feature pe mat reh, sahi features hi model ki jaan hain.**"),
('md', """## Try karo 💪
1. Ek naya feature bana: `sea_view` (0/1), table mein daal ke model dobara train kar.
2. Shaadi ka biodata soch: features kya honge, label kya hoga? Ek chhoti table bana."""),
('md', END[1].format('Features = input columns (X). Label = jawab (y). Ek row = ek example.', 'Train / Test Split')),
])

# ═══════════════════════════════ ML #7 ═══════════════════════════════
build('ML07_Train_Test_Split', [
head(7, 'Train / Test Split · paper leak mat kar',
     'Lalit ne sawaal ratt liye, exam mein 100/100, interview mein fail. Model ke saath bhi yahi hota hai agar usi data pe test karo jis pe padhaya. Isliye data ke do hisse: **80% train, 20% test**. Jaise mummy pateele se ek chawal daba ke check karti hai.',
     '- Data ko 80/20 mein todna\n- "Cheating" wala score (train pe test) vs asli score (test pe)\n- Test data ko tijori mein kyun rakhte hain'),
('md', "## Step 1: Data: padhai ke ghante vs marks"),
('code', """import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

np.random.seed(7)
ghante = np.random.uniform(0, 10, 50).round(1)
marks = (35 + 6 * ghante + np.random.normal(0, 6, 50)).clip(0, 100).round(0)
df = pd.DataFrame({"ghante": ghante, "marks": marks})
df.head()"""),
('md', "## Step 2: 80/20 split\n`test_size=0.2` matlab 20% data alag, tijori mein."),
('code', """X_train, X_test, y_train, y_test = train_test_split(df[["ghante"]], df["marks"], test_size=0.2, random_state=0)
print("Training ke liye:", len(X_train), "students")
print("Testing ke liye: ", len(X_test), "students (model ne inhe kabhi nahi dekha)")"""),
('md', "## Step 3: Model ko sirf training data pe padha"),
('code', """model = DecisionTreeRegressor(random_state=0)   # ye model ratta maarne mein ustaad hai
model.fit(X_train, y_train)"""),
('md', "## Step 4: Cheating score vs asli score"),
('code', """galti_train = mean_absolute_error(y_train, model.predict(X_train))
galti_test = mean_absolute_error(y_test, model.predict(X_test))
print(f"Training data pe galti: {galti_train:.1f} marks  <- paper leak, ratta")
print(f"Test data pe galti:     {galti_test:.1f} marks  <- asli exam")"""),
('md', "Training pe galti bahut **kam** (usne ratt liya), test pe asli galti dikhi. Agar sirf training score dekhta toh lagta model topper hai. **Isliye test data pe kabhi train nahi karte, warna cheating ho jaayegi.**"),
('md', """## Try karo 💪
1. `test_size=0.3` kar ke dekh, numbers kitne badle?
2. `DecisionTreeRegressor(max_depth=2)` laga, ratta kam hua? Training aur test galti dono dekh."""),
('md', END[1].format('Data ke do hisse: train (padhai) + test (asli exam). Test data model ko pehle kabhi mat dikha.', 'Overfitting vs Underfitting')),
])

# ═══════════════════════════════ ML #8 ═══════════════════════════════
build('ML08_Overfitting_vs_Underfitting', [
head(8, 'Overfitting vs Underfitting · ratta vs so jaana',
     'Lalit ne ratta maara: mock mein 100, board mein fail = **Overfitting**. Guddu saal bhar soya: dono mein fail = **Underfitting**. Concept samajh ke padhne wala dono jagah pass = **Generalization** (sweet spot).',
     '- Teen model: bahut simple, sahi, bahut complex\n- Train vs test score dekh ke pehchanna kaun ratta maar raha hai\n- Graph pe teeno ko dekhna'),
('md', "## Step 1: Data bana\nAsli pattern ek curve hai, upar se thoda noise."),
('code', """import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

np.random.seed(3)
x_train = np.sort(np.random.uniform(0, 1, 15))
x_test = np.sort(np.random.uniform(0, 1, 15))
asli = lambda x: np.sin(2 * np.pi * x)
y_train = asli(x_train) + np.random.normal(0, 0.2, 15)
y_test = asli(x_test) + np.random.normal(0, 0.2, 15)"""),
('md', "## Step 2: Teen students (teen model)\n`degree` = model kitna complex hai.\n- degree 1: Guddu (seedhi line, kuch nahi seekha)\n- degree 4: samajhdaar student\n- degree 14: Lalit (har dot ratt liya)"),
('code', """def train(degree):
    m = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    m.fit(x_train.reshape(-1, 1), y_train)
    return m

students = {"Guddu (degree 1)": 1, "Samajhdaar (degree 4)": 4, "Lalit (degree 14)": 14}
for name, d in students.items():
    m = train(d)
    tr = r2_score(y_train, m.predict(x_train.reshape(-1, 1)))
    te = r2_score(y_test, m.predict(x_test.reshape(-1, 1)))
    print(f"{name:22}  train score: {tr:6.2f}   test score: {te:8.2f}")"""),
('md', "Score 1.0 = perfect, 0 = andha andaza, minus = andhe andaze se bhi bura. Lalit train pe 1.0, test pe bada minus (overfit). Guddu dono pe kharab (underfit). Samajhdaar dono pe achha (generalization)."),
('md', "## Step 3: Graph pe dekh"),
('code', """xs = np.linspace(0, 1, 300).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (name, d) in zip(axes, students.items()):
    ax.scatter(x_train, y_train, label="train", color="black")
    ax.scatter(x_test, y_test, label="test", color="orange")
    ax.plot(xs, train(d).predict(xs), color="red")
    ax.set_ylim(-2, 2); ax.set_title(name); ax.legend()
plt.show()"""),
('md', """## Try karo 💪
1. `students` mein degree 2 aur 8 bhi daal. Sweet spot kahan hai?
2. Training points 15 se 100 kar (dono jagah). Lalit ka ratta kam hua?"""),
('md', END[1].format('Train achha + test kharab = Overfitting. Dono kharab = Underfitting. Dono achhe = Generalization.', 'Bias-Variance Tradeoff')),
])

# ═══════════════════════════════ ML #9 ═══════════════════════════════
build('ML09_Bias_Variance_Tradeoff', [
head(9, 'Bias-Variance Tradeoff · bowler ki line aur length',
     'Ek bowler har ball same jagah daalta hai, par stumps se door: **high bias** (consistently galat). Doosra stumps ke aas-paas, par kabhi wide kabhi bouncer: **high variance** (bikhra hua). Achha bowler dono kam rakhta hai.',
     '- Bias aur variance ko cricket pitch pe dekhna\n- Model ko alag-alag data pe train karke variance dekhna\n- Tradeoff: simple model = zyada bias, complex model = zyada variance'),
('md', "## Step 1: Do bowler, 20-20 ball\nTarget = stumps `(0, 0)`."),
('code', """import numpy as np
import matplotlib.pyplot as plt
np.random.seed(9)

bowler_bias = np.random.normal([1.5, 1.5], 0.15, (20, 2))   # tight, par galat jagah
bowler_var = np.random.normal([0, 0], 0.9, (20, 2))        # stumps ke aas paas, par bikhra

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, balls, title in [(axes[0], bowler_bias, "High BIAS: same galti baar baar"), (axes[1], bowler_var, "High VARIANCE: har ball alag")]:
    ax.scatter(balls[:, 0], balls[:, 1], color="red")
    ax.scatter([0], [0], s=300, marker="x", color="black", label="stumps")
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_title(title); ax.legend()
plt.show()"""),
('md', "## Step 2: Ab model ki baat\nModel ko 5 baar **alag-alag data** pe train karte hain (jaise 5 alag match). Dekhte hain uski line kitni badalti hai."),
('code', """from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

asli = lambda x: np.sin(2 * np.pi * x)
xs = np.linspace(0, 1, 200).reshape(-1, 1)

def five_matches(degree):
    lines = []
    for match in range(5):
        x = np.random.uniform(0, 1, 15)
        y = asli(x) + np.random.normal(0, 0.25, 15)
        m = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(x.reshape(-1, 1), y)
        lines.append(m.predict(xs))
    return lines

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, d, title in zip(axes, [1, 4, 12], ["degree 1: high bias", "degree 4: balance", "degree 12: high variance"]):
    for line in five_matches(d):
        ax.plot(xs, line, alpha=0.7)
    ax.plot(xs, asli(xs), "k--", label="asli pattern")
    ax.set_ylim(-2, 2); ax.set_title(title); ax.legend()
plt.show()"""),
('md', """- **degree 1:** paanchon lines ek jaisi (variance kam), par sab galat (bias zyada). Jaise pehla bowler.
- **degree 12:** har match mein line alag nachti hai (variance zyada). Jaise doosra bowler.
- **degree 4:** lines asli pattern ke paas aur aapas mein milti-julti. Sweet spot.

**Tradeoff:** model simple karega toh bias badhega, complex karega toh variance. Beech ka balance dhoondhna hai."""),
('md', """## Try karo 💪
1. `[1, 4, 12]` ki jagah `[2, 6, 9]` laga ke dekh.
2. `five_matches` mein 15 ki jagah 100 points daal. Variance pe kya asar hua?"""),
('md', END[1].format('Bias = consistently galat (bahut simple). Variance = har baar alag (bahut complex). Dono ka balance = achha model.', 'The ML Workflow')),
])

# ═══════════════════════════════ ML #10 ═══════════════════════════════
build('ML10_ML_Workflow_Chai_Tapri', [
head(10, 'The ML Workflow · Bhai ki chai tapri',
     'Model banana sirf 10%, baaki 90% mehnat. Bhai ki tapri pe sawaal: *kal kitne cup bikenge?* Problem → Data → Cleaning → Features → Train → Evaluate → Deploy → Monitor.',
     '- Poore 8 steps, ek hi example pe, chhote-chhote code mein\n- Bimla aunty ki diary wala ganda data saaf karna\n- Naya café khulne pe model ka bigadna (drift)'),
('md', "## Step 1 · PROBLEM\nRoz doodh ya toh bach ke phat jaata hai, ya khatam. **Sawaal: kal kitne cup bikenge?** (jawab ek number hai, toh ye Regression hai)"),
('code', """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
np.random.seed(10)"""),
('md', "## Step 2 · DATA\nTeen mahine (90 din) ka hisaab."),
('code', """din = np.arange(90)
df = pd.DataFrame({
    "din": din,
    "baarish": (np.random.rand(90) < 0.15).astype(int),     # 1 = baarish hui
    "sunday": (din % 7 == 6).astype(int),
    "thand": (din < 30).astype(int),                        # pehla mahina thand
    "match": (np.random.rand(90) < 0.08).astype(int),       # India ka match
})
df["cups"] = (35 + 35 * df.baarish + 15 * df.sunday + 10 * df.thand + 20 * df.match + np.random.normal(0, 4, 90)).round()
df.head()"""),
('md', "Ab Bimla aunty ki diary wali galtiyan: kisi din `500` likh diya (Chintu ne zero extra laga diya) aur kuch din khaali chhod diye."),
('code', """df.loc[47, "cups"] = 500
df.loc[[22, 23, 61], "cups"] = np.nan
df["cups"].plot(title="Ganda data: 500 ka spike aur khaali din"); plt.show()"""),
('md', "## Step 3 · CLEANING\nKachra saaf kar, warna model bhi bakchod banega."),
('code', """print("Khaali din:", df.cups.isna().sum())
df.loc[df.cups > 200, "cups"] = np.nan        # 500 jaisa impossible number hata
df["cups"] = df["cups"].interpolate()         # khaali din ko aas-paas ke din se bhar
df["cups"].plot(title="Saaf data", color="green"); plt.show()"""),
('md', "## Step 4 · FEATURES\nSirf wahi cheezein jo sach mein bikri badhaati hain. Lalit ki *chappal ka colour* nahi!"),
('code', """features = ["baarish", "sunday", "thand", "match"]
X = df[features]
y = df["cups"]"""),
('md', "## Step 5 · TRAIN\nPehle 76 din pe padhai. Aakhri 14 din chhupa ke rakhe (test)."),
('code', """X_train, y_train = X[:76], y[:76]
X_test, y_test = X[76:], y[76:]

model = LinearRegression().fit(X_train, y_train)
for f, c in zip(features, model.coef_):
    print(f"{f:8}: +{c:.0f} cup")"""),
('md', "Model ne khud seekha: baarish mein lagbhag +35 cup (double!), Sunday aur India match pe bhi extra cup."),
('md', "## Step 6 · EVALUATE\nChhupe hue 14 din pe model se poochh, asli bikri se mila."),
('code', """pred = model.predict(X_test)
print("Average galti:", round(mean_absolute_error(y_test, pred), 1), "cup")
plt.plot(y_test.values, label="asli bikri", marker="o")
plt.plot(pred, label="model ka andaza", linestyle="--")
plt.legend(); plt.title("Test: aakhri 14 din"); plt.show()"""),
('md', "## Step 7 · DEPLOY\nAb roz subah ek function chala, wo bata dega kitna doodh laana hai (1 cup ≈ 150 ml doodh)."),
('code', """def kal_ka_hisaab(baarish, sunday, thand=0, match=0):
    kal = pd.DataFrame([[baarish, sunday, thand, match]], columns=features)
    cups = int(model.predict(kal)[0])
    print(f"☕ Kal: {cups} cup  ·  🥛 {cups * 0.15:.1f} litre doodh")

kal_ka_hisaab(baarish=1, sunday=0)
kal_ka_hisaab(baarish=0, sunday=1)"""),
('md', "## Step 8 · MONITOR\nSaamne naya café khul gaya. Model ko pata nahi, wo purana pattern hi bolta rahega."),
('code', """naye_din = pd.DataFrame({"baarish": np.zeros(20, int), "sunday": [1 if i % 7 == 6 else 0 for i in range(20)], "thand": 0, "match": 0})
asli = model.predict(naye_din) + np.random.normal(0, 3, 20) - np.where(np.arange(20) >= 8, 18, 0)   # din 8 se café ne 18 cup kha liye
andaza = model.predict(naye_din)

plt.plot(andaza, "--", label="model ka andaza")
plt.plot(asli, label="asli bikri")
plt.axvline(8, color="purple", linestyle=":", label="café khula")
plt.legend(); plt.title("DRIFT: model purana ho gaya"); plt.show()

galti = np.abs(asli - andaza)
print("Café se pehle galti:", galti[:8].mean().round(1), " | baad mein:", galti[8:].mean().round(1))"""),
('md', "Galti achanak badh gayi = **drift**. Ab naya data jod ke model **phir se train** kar. Ye loop chalta rehta hai: Data → Deploy → Monitor → phir Data."),
('md', """## Try karo 💪
1. Step 2 mein ek naya feature `chhutti` (holiday) bana aur Step 4 mein jod.
2. Step 8 ke baad, café wale din ka data `df` mein jod ke model dobara train kar."""),
('md', END[1].format('ML Workflow: Problem → Data → Cleaning → Features → Train → Evaluate → Deploy → Monitor, aur phir se.', 'Linear Regression')),
])
# ═══════════════════════════════ ML #11 ═══════════════════════════════
build('ML11_Linear_Regression_Ghar_ka_Daam', [
head(11, 'Linear Regression · Ghar ka size vs daam',
     'Graph paper pe har ghar ek dot. Dots ke beech ek seedhi line: **y = m x + c**. m = slope (har 100 sq ft pe daam kitna badhta hai), c = intercept (zero size pe bhi broker ka 10 lakh). Line aur asli daam ka farak = error, errors ka square karke average = MSE, aur m, c ko thoda thoda hila ke MSE kam karna = gradient descent.',
     '- Ghar ke data ko graph pe dots banana\n- Haath se line banana (m = 8, c = 10) aur 700 sq ft ka daam nikaalna\n- Error aur MSE khud calculate karna\n- Gradient descent khud likhna: m aur c ko thoda thoda hilana\n- sklearn se same jawab, aur seedhi line ki limit (bungalow)'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression"""),
('md', "## Step 2: Ghar ka data\n8 ghar. `size` square feet mein, `daam` lakh mein. Reel wale graph paper ke wahi dots."),
('code', """size = np.array([400, 500, 600, 700, 800, 900, 1000, 1200])   # sq ft
daam = np.array([36, 50, 64, 60, 80, 78, 96, 100])             # lakh

plt.scatter(size, daam, s=80, color="black")
plt.xlabel("Size (sq ft)"); plt.ylabel("Daam (lakh)")
plt.title("Har ghar ek dot"); plt.grid(True); plt.show()"""),
('md', "Dekh: ghar jitna bada, daam utna upar. Dots lagbhag ek seedhi line mein hain."),
('md', "## Step 3: Seedhi line, y = m x + c\nAasaani ke liye `x` = size / 100 (yaani kitne dabbe, 1 dabba = 100 sq ft).\n- **m (slope):** har 100 sq ft pe daam kitna badhta hai. Hum lete hain **8 lakh**.\n- **c (intercept):** size zero ho tab bhi daam. Hum lete hain **10 lakh** (broker ka katt 😄)."),
('code', """x = size / 100          # dabbe
m, c = 8, 10

def line(x, m, c):
    return m * x + c

plt.scatter(size, daam, s=80, color="black", label="asli ghar")
xs = np.linspace(0, 13, 50)
plt.plot(xs * 100, line(xs, m, c), color="orange", linewidth=3, label="y = 8x + 10")
plt.xlabel("Size (sq ft)"); plt.ylabel("Daam (lakh)"); plt.legend(); plt.grid(True); plt.show()"""),
('md', "## Step 4: 700 sq ft ka ghar kitne ka?\n7 dabbe × 8 = 56, plus 10 = **66 lakh**."),
('code', """print("700 sq ft ka andaza:", line(7, m, c), "lakh")"""),
('md', "## Step 5: Error\nAsli daam line pe nahi baithta. **Error = asli daam − line ka daam.**"),
('code', """andaza = line(x, m, c)
error = daam - andaza
for s, a, p, e in zip(size, daam, andaza, error):
    print(f"{s:5} sq ft | asli {a:4} | line {p:5.0f} | error {e:+.0f}")"""),
('md', "Kuch error plus hain, kuch minus. Seedha jod diya toh +6 aur −6 cancel ho jaayenge, aur lagega line perfect hai. Isliye **square** karte hain (sab plus ho jaata hai), phir **average**. Yahi **MSE (Mean Squared Error)**."),
('code', """def mse(m, c):
    return np.mean((daam - line(x, m, c)) ** 2)

print("Achhi line  (m=8, c=10) ka MSE:", round(mse(8, 10), 1))
print("Buri line   (m=3, c=45) ka MSE:", round(mse(3, 45), 1))"""),
('md', "MSE jitna kam, line utni sahi. Ab sawaal: **best m aur c kaise milega?**"),
('md', "## Step 6: Gradient descent, khud likh ke\nModel random line se shuru karta hai, phir har step pe m aur c ko **thoda thoda** us taraf hilata hai jahan MSE kam ho. Har step = ek jhatka."),
('code', """m, c = 3.0, 45.0        # random shuruaat
lr = 0.01               # har jhatke ka size (learning rate)
history = []

for step in range(20001):
    galti = line(x, m, c) - daam
    dm = 2 * np.mean(galti * x)     # MSE kis taraf badhta hai, m ke hisaab se
    dc = 2 * np.mean(galti)         # aur c ke hisaab se
    m -= lr * dm                    # ulti taraf chal, neeche ki taraf
    c -= lr * dc
    history.append(mse(m, c))
    if step in (0, 10, 100, 1000, 5000, 20000):
        print(f"step {step:5}: m = {m:5.2f}, c = {c:5.2f}, MSE = {mse(m, c):6.1f}")"""),
('code', """plt.plot(history)
plt.yscale("log"); plt.xlabel("step (jhatka)"); plt.ylabel("MSE")
plt.title("Har jhatke pe MSE neeche"); plt.grid(True); plt.show()"""),
('md', "## Step 7: sklearn se check\nYahi kaam `LinearRegression` ek line mein karta hai."),
('code', """model = LinearRegression().fit(x.reshape(-1, 1), daam)
print("sklearn:   m =", round(model.coef_[0], 2), " c =", round(model.intercept_, 2))
print("humara GD: m =", round(m, 2), " c =", round(c, 2))
print("700 sq ft ka daam:", round(model.predict([[7]])[0], 1), "lakh")"""),
('md', "Dono ka jawab almost same. Matlab humne gradient descent sahi likha. 🎉"),
('md', "## Step 8: Seedhi line ki limit\nBade bungalow ka daam seedha nahi, **rocket** ki tarah badhta hai. Seedhi line wahan fail."),
('code', """big_size = np.array([2000, 2600, 3400])
big_daam = np.array([210, 300, 450])

xs = np.linspace(0, 36, 100)
plt.scatter(size, daam, color="black", label="normal ghar")
plt.scatter(big_size, big_daam, color="crimson", s=100, label="bungalow")
plt.plot(xs * 100, model.predict(xs.reshape(-1, 1)), color="orange", linewidth=3, label="seedhi line")
plt.xlabel("Size (sq ft)"); plt.ylabel("Daam (lakh)"); plt.legend(); plt.grid(True); plt.show()

for s, a in zip(big_size, big_daam):
    print(f"{s} sq ft: asli {a} lakh, line bolti {model.predict([[s / 100]])[0]:.0f} lakh")"""),
('md', "Line bungalow ka daam bahut kam batati hai. Jab data mod leta hai, toh seedhi line kaafi nahi. (Iska ilaaj aage ke episodes mein.)"),
('md', """## Try karo 💪
1. Step 6 mein `lr = 0.02` aur `lr = 0.001` karke dekh. Kya hota hai?
2. Ek naya ghar jod: 1100 sq ft, 95 lakh. Phir se model train kar, m aur c kitna badla?
3. Step 5 mein MSE ki jagah errors ka seedha average nikaal. Kyun bekaar hai?"""),
('md', END[1].format('y = m x + c. m = slope, c = intercept. Error ka square ka average = MSE. Gradient descent = m aur c ko thoda thoda hila ke MSE kam karna.', 'Cost Function')),
])
# ═══════════════════════════════ ML #12 ═══════════════════════════════
build('ML12_Cost_Function_MSE_Galti_ki_Saza', [
head(12, 'Cost Function / MSE · Galti ki saza ka number',
     'Model ghar ka daam guess karta hai (seedhi line). **Residual = asli daam − guess.** Errors seedha jodo toh +3 aur −3 cancel, total 0, model bolega "main perfect hoon" (jhooth). Isliye har error ka **square**: 3 ka error = 9 ka dabba, 10 ka error = 100 ka dabba. Saare dabbon ka average = **MSE = avg(error²)**. Model ka ek hi kaam: MSE kam karna.',
     '- Residual (error) khud nikaalna\n- Dekhna ki seedha jodna kyun dhoka deta hai\n- Square karke error ko graph pe dabba banana\n- MSE ka function khud likhna aur lines compare karna\n- Cost curve dekhna: MSE ka sabse neecha point = best line'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle"""),
('md', "## Step 2: Ghar ka data aur model ka guess\n6 ghar. `size` square feet mein, `daam` lakh mein (reel wale graph ke wahi dots).\nModel ka guess ek seedhi line hai: **daam = 2 + size / 50**."),
('code', """size = np.array([200, 350, 500, 600, 700, 800])   # sq ft
daam = np.array([9, 6, 13, 13, 18, 8])             # lakh (asli)

def guess(size, m=1, c=2):
    return m * size / 50 + c                       # model ka andaza

xs = np.linspace(0, 1000, 50)
plt.scatter(size, daam, s=90, color="black", label="asli ghar")
plt.plot(xs, guess(xs), color="orange", linewidth=3, label="model ka guess")
plt.xlabel("Size (sq ft)"); plt.ylabel("Daam (lakh)"); plt.legend(); plt.grid(True); plt.show()"""),
('md', "## Step 3: Residual (error)\n**Residual = asli daam − guess.** Dot line ke upar ho toh plus, neeche ho toh minus."),
('code', """residual = daam - guess(size)
for s, a, g, r in zip(size, daam, guess(size), residual):
    print(f"{s:4} sq ft | asli {a:3} | guess {g:4.0f} | residual {r:+.0f} lakh")"""),
('md', "## Step 4: Seedha jod ke dekh 🤡\nPehle do ghar: +3 aur −3."),
('code', """print("Pehle do ghar ka total:", residual[0] + residual[1])"""),
('md', "Total 0! Lagta hai model perfect hai, par dono ghar pe 3-3 lakh ki galti hai. Aur dekh, ek **bilkul bekaar flat line** (sab ghar ka ek hi daam) ka total bhi 0 aata hai:"),
('code', """flat = np.full(len(daam), daam.mean())     # har ghar ka ek hi daam: average
print("Flat line ka guess:", round(daam.mean(), 2), "lakh har ghar ka")
print("Flat line ke residuals ka total:", round(np.sum(daam - flat), 6))"""),
('md', "Minus waale plus waalon ko cancel kar dete hain. Isliye seedha jodna **dhoka** hai."),
('md', "## Step 5: Square kar\nSquare hamesha plus hota hai: (+3)² = 9, (−3)² = 9. Aur bada error **bahut** bada ho jaata hai: 10² = 100."),
('code', """for r in residual:
    print(f"error {r:+.0f}  →  square {r**2:.0f}")"""),
('md', "Graph pe har square ek asli **dabba** hai (1 dabba = 1 lakh × 1 lakh ka box). Dekh 100 wala dabba kitna bada hai:"),
('code', """fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(xs, guess(xs), color="orange", linewidth=3)
for s, a, r in zip(size, daam, residual):
    side = abs(r)
    bottom = min(a, a - r)
    left = s if s / 50 + side <= 20 else s - side * 50
    ax.add_patch(Rectangle((left, bottom), side * 50, side, color="crimson", alpha=0.35))
ax.scatter(size, daam, s=90, color="black", zorder=3)
ax.set_xlim(0, 1000); ax.set_ylim(0, 20)
ax.set_aspect(50)                  # 50 sq ft = 1 lakh, taaki dabbe square dikhein
ax.set_xlabel("Size (sq ft)"); ax.set_ylabel("Daam (lakh)"); ax.set_title("Har error ka dabba"); ax.grid(True); plt.show()"""),
('md', "## Step 6: MSE = average of error²\nSaare dabbon ka average. Yahi **cost function** hai: model ki galti ki saza ka ek number."),
('code', """def mse(m, c):
    error = daam - guess(size, m, c)
    return np.mean(error ** 2)

print("Squares:", (residual ** 2).astype(int))
print("MSE = (9+9+1+1+4+100) / 6 =", round(mse(1, 2), 2))"""),
('md', "## Step 7: Lines compare kar\nMSE jitna kam, line utni achhi. Teen lines dekh:"),
('code', """lines = {"tedhi buri line (m=-0.35, c=15)": (-0.35, 15),
         "model ka guess  (m=1, c=2)":       (1, 2)}
m_best, c_best = np.polyfit(size / 50, daam, 1)      # best line (least squares)
lines[f"best line (m={m_best:.2f}, c={c_best:.2f})"] = (m_best, c_best)

for name, (m, c) in lines.items():
    print(f"{name:38} MSE = {mse(m, c):6.2f}")
    plt.plot(xs, guess(xs, m, c), linewidth=3, label=name)
plt.scatter(size, daam, s=90, color="black")
plt.xlabel("Size (sq ft)"); plt.ylabel("Daam (lakh)"); plt.legend(fontsize=8); plt.grid(True); plt.show()"""),
('md', "## Step 8: Cost curve\nc ko best pe rakh ke, m ko hila ke MSE dekh. Ek **katori (bowl)** banti hai. Sabse neecha point = best m."),
('code', """ms = np.linspace(-1, 2, 100)
costs = [mse(m, c_best) for m in ms]
plt.plot(ms, costs, linewidth=3)
plt.scatter([m_best], [mse(m_best, c_best)], color="crimson", s=120, zorder=3, label="sabse kam MSE")
plt.xlabel("m (slope)"); plt.ylabel("MSE (cost)"); plt.title("Cost curve: neeche jaana hai"); plt.legend(); plt.grid(True); plt.show()"""),
('md', "Is katori mein neeche kaise utrein, kis taraf aur kitna? Wahi **Gradient Descent** hai (agla episode)."),
('md', "## Step 9: sklearn se check"),
('code', """from sklearn.metrics import mean_squared_error
print("Humara MSE: ", round(mse(1, 2), 2))
print("sklearn MSE:", round(mean_squared_error(daam, guess(size)), 2))"""),
('md', """## Try karo 💪
1. Step 6 mein square ki jagah `abs(error)` ka average nikaal (MAE). 10 lakh wala ghar ab kitna farak daalta hai?
2. 800 sq ft wale ghar ka daam 8 se 18 kar de. MSE kitna gira?
3. Step 8 mein m ki jagah c ko hila ke cost curve bana."""),
('md', END[1].format('Residual = asli − guess. Seedha jodo toh plus-minus cancel, isliye square. MSE = avg(error²) = cost function. Bada error, badi saza. Model ka kaam: MSE kam karna.', 'Gradient Descent')),
])
# ═══════════════════════════════ ML #13 ═══════════════════════════════
build('ML13_Gradient_Descent_Pahaad_se_Neeche', [
head(13, 'Gradient Descent · Andhere mein pahaad se neeche',
     'Raat hai, pahaad ki choti pe phase ho, kuch dikhta nahi. Pair se zameen chhoo ke dekh: jidhar zameen **neeche** jaa rahi, udhar **ek kadam**. Phir dekh, phir kadam. Yahi **gradient descent** hai. ML mein pahaad = **error (MSE)**, ghaati = sabse kam error. Gradient (slope) upar ki taraf ishaara karta hai, isliye hum **ulta** chalte hain: **w = w − lr × gradient**.',
     '- Ek chhote se pahaad (curve) pe gradient descent khud chalana\n- Dekhna ki kadam neeche jaate jaate chhote kyun hote hain\n- lr (kadam ka size) bada rakha toh ghaati ke paar kyun girte hain\n- Ghar ke daam wale data pe m aur c dono ko har step pe update karna\n- Line ko dots ke paas aate dekhna, aur sklearn se match karna'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression"""),
('md', "## Step 2: Ek simple pahaad\nError ka curve: **error = w²**. Sabse neeche point w = 0 pe hai (ghaati)."),
('code', """def error(w):
    return w ** 2

def gradient(w):          # slope = 2w
    return 2 * w

ws = np.linspace(-4, 4, 100)
plt.plot(ws, error(ws), linewidth=3, color="goldenrod")
plt.xlabel("w (m ya c)"); plt.ylabel("error"); plt.title("Error ki ghaati"); plt.grid(True); plt.show()"""),
('md', "## Step 3: Slope dekh\nw = 3 pe slope **+6** (plus) hai, matlab right side error **badhta** hai (upar). w = −3 pe slope **−6**, left side upar.\nGradient hamesha **upar** ki taraf ishaara karta hai, isliye hum **minus** lagake ulta chalte hain."),
('code', """for w in [-3, -1, 0, 1, 3]:
    print(f"w = {w:+}  slope = {gradient(w):+}")"""),
('md', "## Step 4: Gradient descent, haath se\nFormula: **w = w − lr × gradient**. Shuru w = −3.5 se, lr = 0.2."),
('code', """w, lr = -3.5, 0.2
path = [w]
for step in range(10):
    w = w - lr * gradient(w)
    path.append(w)
    print(f"step {step + 1:2}: w = {w:+.3f}   error = {error(w):.4f}")"""),
('md', "Pehla kadam bada, phir chhota, phir aur chhota. Kyunki neeche **dhalaan kam** hoti jaati hai, toh gradient chhota, toh kadam chhota."),
('code', """path = np.array(path)
plt.plot(ws, error(ws), linewidth=3, color="goldenrod")
plt.plot(path, error(path), "o-", color="crimson", label="kadam")
plt.xlabel("w"); plt.ylabel("error"); plt.legend(); plt.grid(True); plt.show()"""),
('md', "## Step 5: Kadam bada rakha toh? 🍑\nlr = 1.05 rakh ke dekh. Har kadam ghaati ke **paar** chala jaata hai."),
('code', """def chalo(lr, w=-3.5, steps=8):
    path = [w]
    for _ in range(steps):
        w = w - lr * gradient(w)
        path.append(w)
    return np.array(path)

for lr in [0.05, 0.2, 1.05]:
    p = chalo(lr)
    plt.plot(p, error(p), "o-", label=f"lr = {lr}")
    print(f"lr = {lr}: aakhri w = {p[-1]:+.2f}")
plt.plot(ws, error(ws), color="goldenrod", linewidth=3)
plt.ylim(0, 30); plt.legend(); plt.grid(True); plt.show()"""),
('md', "lr chhota: bahut dheere. lr theek: jaldi ghaati mein. lr bahut bada: ghaati ke paar, seedha gaand ke bal. (Iski poori kahani: **Learning Rate**, agla episode.)"),
('md', "## Step 6: Asli kaam, ghar ka daam\nWahi 6 ghar. Line: **daam = m × size + c** (size 100 sq ft units mein). Ab do knob hain: m aur c."),
('code', """size = np.array([2, 3.5, 5, 6, 7, 8])          # 100 sq ft units
daam = np.array([9, 6, 13, 13, 18, 8])         # lakh

def mse(m, c):
    return np.mean((daam - (m * size + c)) ** 2)

def grads(m, c):
    err = (m * size + c) - daam
    return 2 * np.mean(err * size), 2 * np.mean(err)   # dMSE/dm, dMSE/dc"""),
('md', "## Step 7: Har kadam pe m aur c dono update"),
('code', """m, c, lr = -0.5, 16.0, 0.01
history = []
for step in range(3000):
    gm, gc = grads(m, c)
    m = m - lr * gm
    c = c - lr * gc
    history.append(mse(m, c))
    if step in [0, 1, 2, 10, 100, 1000, 2999]:
        print(f"step {step + 1:4}: m = {m:.3f}  c = {c:.3f}  MSE = {mse(m, c):.3f}")"""),
('code', """plt.plot(history)
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("MSE"); plt.title("Har kadam pe error neeche"); plt.grid(True); plt.show()"""),
('md', "## Step 8: Line dots ke paas aati hai"),
('code', """xs = np.linspace(0, 10, 50)
plt.scatter(size, daam, s=90, color="black", label="ghar")
for k, (mm, cc) in enumerate([(-0.5, 16.0), (m, c)]):
    plt.plot(xs, mm * xs + cc, linewidth=3, label=["shuru ki line", "gradient descent ke baad"][k])
plt.xlabel("Size (100 sq ft)"); plt.ylabel("Daam (lakh)"); plt.legend(); plt.grid(True); plt.show()"""),
('md', "## Step 9: sklearn se check"),
('code', """model = LinearRegression().fit(size.reshape(-1, 1), daam)
print("sklearn:   m =", round(model.coef_[0], 3), " c =", round(model.intercept_, 3))
print("humara GD: m =", round(m, 3), " c =", round(c, 3))"""),
('md', "Same jawab. Slope zero pe kadam band, wahi best m aur c. 🎉"),
('md', """## Try karo 💪
1. Step 7 mein `lr = 0.05` kar. MSE neeche aata hai ya phat jaata hai?
2. Steps 3000 se 50 kar de. m aur c best tak pahunche?
3. Shuru ka m aur c badal (jaise m = 3, c = 0). Kya phir bhi wahi ghaati milti hai?"""),
('md', END[1].format('Gradient = slope, upar ki taraf. Ulta chalo: w = w − lr × gradient. Har kadam pe m aur c update. Neeche dhalaan kam toh kadam chhota. Slope zero = best. lr bada = ghaati ke paar.', 'Learning Rate')),
])
# ═══════════════════════════════ ML #14 ═══════════════════════════════
build('ML14_Learning_Rate_Babloo_vs_Guddu', [
head(14, 'Learning Rate · Babloo ki chhalaang vs Guddu ki ungli',
     'Pahaad = model ki galti, ghaati = sabse kam galti. **Babloo** ek chhalaang mein pahunchna chahta tha, ghaati ke **paar** nikal gaya, har baar pehle se bhi upar. **Guddu** roz ek ungli chala, sahi taraf, par daadhi safed ho gayi aur ghaati abhi bhi door. Kadam kitna bada ho, wahi number hai **learning rate (lr)**.',
     '- Same pahaad pe 3 lr chalana: zyada bada, zyada chhota, sahi waala\n- Overshoot aur diverge apni aankhon se dekhna\n- Samajhna ki lr ki limit kahan se aati hai\n- Error ka graph dekh ke lr ghatana ya badhana\n- Ghar ke daam wale data pe sahi lr dhoondhna'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt"""),
('md', "## Step 2: Wahi pahaad, wahi kadam\nGalti = **w²**, ghaati w = 0 pe. Sab w = −10 se shuru karenge, jahan galti = 100 hai (reel jaisa hi).\n\nKadam ka formula: **w = w − lr × gradient**. Sirf `lr` badlega, baaki sab same."),
('code', """def galti(w):
    return w ** 2

def gradient(w):          # dhalaan (slope)
    return 2 * w

def chalo(lr, steps, w=-10.0):
    raasta = [w]
    for _ in range(steps):
        w = w - lr * gradient(w)
        raasta.append(w)
    return np.array(raasta)"""),
('md', "## Step 3: Babloo, lr = 1.1 (zyada bada)\nDekh: w ka sign har baar palat raha hai. Matlab har kadam mein ghaati ke **paar** (overshoot). Aur galti **badh** rahi hai, isko bolte hain **diverge**."),
('code', """babloo = chalo(lr=1.1, steps=8)
for i, w in enumerate(babloo):
    print(f"step {i}: w = {w:+7.2f}   galti = {galti(w):8.1f}")"""),
('md', "## Step 4: Guddu, lr = 0.001 (zyada chhota)\nGalti kam ho rahi hai, toh taraf sahi hai. Par itna dheere..."),
('code', """guddu = chalo(lr=0.001, steps=8)
for i, w in enumerate(guddu):
    print(f"step {i}: w = {w:+7.3f}   galti = {galti(w):8.2f}")"""),
('md', "## Step 5: Sahi waala, lr = 0.1\nNa zyada bada, na zyada chhota. Seedha tale pe."),
('code', """sahi = chalo(lr=0.1, steps=20)
for i in [0, 1, 2, 4, 8, 12, 20]:
    print(f"step {i:2}: w = {sahi[i]:+7.3f}   galti = {galti(sahi[i]):8.3f}")"""),
('md', "## Step 6: Teeno ek saath (reel wala scene)"),
('code', """fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
ws = np.linspace(-20, 20, 200)
scenes = [("Babloo: lr = 1.1", chalo(1.1, 3), "crimson"),
          ("Guddu: lr = 0.001", chalo(0.001, 8), "royalblue"),
          ("Sahi waala: lr = 0.1", chalo(0.1, 12), "seagreen")]
for ax, (naam, raasta, rang) in zip(axes, scenes):
    ax.plot(ws, galti(ws), color="goldenrod", linewidth=3)
    ax.plot(raasta, galti(raasta), "o-", color=rang)
    ax.set_title(naam); ax.set_xlabel("w"); ax.grid(True)
axes[0].set_ylabel("galti")
plt.show()"""),
('md', "## Step 7: Kitne kadam lagenge?\nGalti ko 100 se 0.01 tak laana hai. Ginte hain."),
('code', """def kitne_kadam(lr, w=-10.0, limit=100000):
    kadam = 0
    while galti(w) > 0.01 and kadam < limit:
        w = w - lr * gradient(w)
        kadam += 1
        if galti(w) > 1e6:
            return "udd gaya (diverge)"
    return kadam if kadam < limit else "kabhi nahi pahuncha"

for lr in [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0, 1.1]:
    print(f"lr = {lr:<7} kadam = {kitne_kadam(lr)}")"""),
('md', """Teen mazedaar baatein:
- **lr = 0.5** pe ek hi kadam mein pahunch gaya. Ye sirf is simple pahaad ka luck hai, asli data mein aisa nahi hota.
- **lr = 1.0** pe −10 se +10, phir +10 se −10. Zindagi bhar jhoolta rahega.
- **lr > 1.0** pe diverge.

Kyun? Har kadam mein `w` ko `(1 − 2 × lr)` se guna kar rahe hain. Ye number −1 se 1 ke beech hai toh w chhota hota jaata hai, bahar gaya toh bada."""),
('code', """for lr in [0.001, 0.1, 0.5, 1.0, 1.1]:
    print(f"lr = {lr:<6} har kadam pe w × {1 - 2 * lr:+.3f}")"""),
('md', "## Step 8: Asli kaam, ghar ka daam\nML #13 wala hi data. Line: **daam = m × size + c**."),
('code', """size = np.array([2, 3.5, 5, 6, 7, 8])          # 100 sq ft units
daam = np.array([9, 6, 13, 13, 18, 8])         # lakh

def train(lr, steps=300, m=0.0, c=0.0):     # line zero se shuru
    history = []
    for _ in range(steps):
        err = (m * size + c) - daam
        history.append(np.mean(err ** 2))
        if history[-1] > 1e6:        # udd gaya, ab rukna hi theek hai
            break
        m = m - lr * 2 * np.mean(err * size)
        c = c - lr * 2 * np.mean(err)
    return m, c, history"""),
('md', "## Step 9: Error ka graph dekh, lr samajh\nAsli zindagi mein pahaad dikhta nahi. Sirf **error ka graph** dikhta hai. Usi se pata chalta hai lr kaisa hai."),
('code', """for lr in [0.0001, 0.001, 0.01, 0.033]:
    m, c, history = train(lr, steps=60)
    plt.plot(history, linewidth=2, label=f"lr = {lr}")
    print(f"lr = {lr:<7} pehla MSE = {history[0]:6.1f}   {len(history)} kadam baad = {history[-1]:.1f}")
plt.ylim(0, 250); plt.xlabel("step"); plt.ylabel("MSE"); plt.legend(); plt.grid(True); plt.show()"""),
('md', """- Error **hil hi nahi raha** ya bahut dheere gir raha: lr **badha**
- Error **uchhal raha** hai ya badh raha (laal line): lr **ghata**
- Error aaram se gir ke seedha ho gaya: sahi hai

Dhyan de: w² wale pahaad pe lr = 0.1 mast chala tha, par yahan 0.033 pe hi phat gaya. **Sahi lr har data ke liye alag hota hai.**"""),
('md', "## Step 10: lr kaise dhoondhe?\nAasaan tareeka: 10-10 guna ke farak se try kar (0.0001, 0.001, 0.01, 0.1) aur jisme error sabse neeche aaya wo rakh. Zyadatar shuruaat **0.001 se 0.1** ke beech hoti hai."),
('code', """best_lr, best_mse = None, float("inf")
for lr in [0.0001, 0.001, 0.01, 0.1]:
    m, c, history = train(lr)
    aakhri = history[-1]
    print(f"lr = {lr:<7} aakhri MSE = {aakhri:.2f}" + ("   (udd gaya)" if aakhri > 1e6 else ""))
    if aakhri < best_mse:
        best_lr, best_mse = lr, aakhri
print("\\nSabse achha lr:", best_lr)"""),
('md', """## Try karo 💪
1. Step 3 mein `lr = 0.95` kar. Paar jaata hai, par kya phir bhi ghaati tak pahunchta hai?
2. Step 7 ki list mein 0.05 aur 0.3 daal. Kaun jeeta?
3. Step 9 mein lr = 0.03 aur 0.032 try kar. Kahan se error badhna shuru hota hai?"""),
('md', END[1].format('Learning rate (lr) = kadam ka size. Zyada bada = overshoot, phir diverge. Zyada chhota = sahi taraf par bahut slow. Shuruaat zyadatar 0.001 se 0.1 ke beech. Error uchhal raha toh ghata, hil nahi raha toh badha.', 'Multiple Linear Regression')),
])
# ═══════════════════════════════ ML #15 ═══════════════════════════════
build('ML15_Multiple_Linear_Regression_Saare_Features_Daal', [
head(15, 'Multiple Linear Regression · Saare features daal',
     'Do ghar, dono 700 sq ft. Ek 40 lakh, doosra 1 crore. Sirf size se daam nahi bata sakte. Isliye **saare features** daalo: size, location, floor, umar. Har feature (x) ka apna **weight (w)** = daam pe uska asar. Har x ko uske w se guna karo, sab jodo, upar se **b** (base). **y = w₁x₁ + w₂x₂ + … + b**.',
     '- Dekhna ki ek feature (size) kyun kaafi nahi\n- Haath se weights laga ke daam nikaalna (Lalit ka ghar = 82 lakh)\n- 200 ghar ke data se model ko weights khud seekhne dena\n- Minus weight (umar) aur 1/0 wala feature (posh) samajhna\n- Ek feature vs saare features: kaunsa model kam galti karta hai'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error"""),
('md', "## Step 2: Do ghar, same size, alag daam\nDono 700 sq ft. Fark kahan se aaya?"),
('code', """do_ghar = pd.DataFrame({
    "size (100 sq ft)": [7, 7],
    "posh (1/0)":       [0, 1],
    "floor":            [0, 10],
    "umar (saal)":      [30, 0],
    "daam (lakh)":      [40, 100],
}, index=["gaon wala", "posh wala"])
do_ghar"""),
('md', "Size same hai, par location, floor aur umar alag. Yahi cheezein daam hila rahi hain."),
('md', "## Step 3: Weights haath se (reel wale)\nHar feature ka weight = uska asar. **b** = base daam (broker ka katt 😂)."),
('code', """w = {"size": 8, "posh": 20, "floor": 2, "umar": -1}
b = 10

def daam(size, posh, floor, umar):
    return w["size"] * size + w["posh"] * posh + w["floor"] * floor + w["umar"] * umar + b"""),
('md', "## Step 4: Lalit ka ghar\n700 sq ft, posh location, teesra floor, 10 saal purana."),
('code', """size, posh, floor, umar = 7, 1, 3, 10
print("size :", w["size"], "x", size,  "=", w["size"] * size)
print("posh :", w["posh"], "x", posh,  "=", w["posh"] * posh)
print("floor:", w["floor"], "x", floor, "=", w["floor"] * floor)
print("umar :", w["umar"], "x", umar,  "=", w["umar"] * umar)
print("b    :", b)
print("TOTAL =", daam(size, posh, floor, umar), "lakh")"""),
('md', "Umar ka weight **minus** hai, isliye purana ghar daam ghataata hai."),
('md', "## Step 5: Asli kaam, 200 ghar ka data\nAsli duniya mein weights koi nahi batata. Hum 200 ghar banate hain (thoda random shor ke saath) aur model ko khud weights dhoondhne dete hain."),
('code', """rng = np.random.default_rng(15)
n = 200
data = pd.DataFrame({
    "size":  rng.uniform(3, 15, n).round(1),     # 300 se 1500 sq ft
    "posh":  rng.integers(0, 2, n),               # 1 = posh, 0 = nahi
    "floor": rng.integers(0, 12, n),
    "umar":  rng.integers(0, 40, n),
})
data["daam"] = (8 * data["size"] + 20 * data["posh"] + 2 * data["floor"] - 1 * data["umar"] + 10
                + rng.normal(0, 5, n)).round(1)
data.head()"""),
('md', "## Step 6: Model ko seekhne de"),
('code', """X = data[["size", "posh", "floor", "umar"]]
y = data["daam"]
model = LinearRegression().fit(X, y)

for naam, wt in zip(X.columns, model.coef_):
    print(f"{naam:6} weight = {wt:+.2f}")
print(f"b (base)     = {model.intercept_:+.2f}")"""),
('md', "Model ne khud **8, 20, 2, −1** aur **b ≈ 10** dhoondh liya. Humne sirf data diya tha. 🤖"),
('code', """lalit = pd.DataFrame([[7, 1, 3, 10]], columns=X.columns)
print("Model bolta hai Lalit ka ghar:", round(model.predict(lalit)[0], 1), "lakh")"""),
('md', "## Step 7: Ek feature vs saare features\nSirf size wala model banao aur galti (MSE) compare karo."),
('code', """sirf_size = LinearRegression().fit(data[["size"]], y)
mse_ek = mean_squared_error(y, sirf_size.predict(data[["size"]]))
mse_sab = mean_squared_error(y, model.predict(X))
print("Sirf size ka MSE:   ", round(mse_ek, 1))
print("Saare features ka MSE:", round(mse_sab, 1))

plt.bar(["sirf size", "saare features"], [mse_ek, mse_sab], color=["crimson", "seagreen"])
plt.ylabel("MSE (galti)"); plt.title("Ek feature se kya ukhaadega?"); plt.show()"""),
('md', "## Step 8: Asli vs model ka andaza\nDots diagonal line ke jitna paas, model utna sahi."),
('code', """fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, pred, naam in [(ax[0], sirf_size.predict(data[["size"]]), "sirf size"), (ax[1], model.predict(X), "saare features")]:
    a.scatter(y, pred, s=15, alpha=0.6)
    a.plot([y.min(), y.max()], [y.min(), y.max()], color="orange", linewidth=2)
    a.set_title(naam); a.set_xlabel("asli daam"); a.grid(True)
ax[0].set_ylabel("model ka daam"); plt.show()"""),
('md', """## Try karo 💪
1. Step 5 mein `posh` ka weight 20 se 50 kar de. Model naya weight pakad paata hai?
2. Ek naya feature jod: `kamre` (1 se 4), weight 5. Formula mein ek term badhega, model phir bhi seekhega?
3. Step 7 mein sirf `size` aur `posh` wala model bana. MSE kitna gira?"""),
('md', END[1].format('Feature (x) = ghar ki cheez. Weight (w) = daam pe uska asar, minus bhi ho sakta hai. Har x × w, sab jodo, + b. y = w₁x₁ + w₂x₂ + … + b. Weights model data se khud seekhta hai.', 'Polynomial Regression')),
])
# ═══════════════════════════════ ML #16 ═══════════════════════════════
build('ML16_Polynomial_Regression_Chakka_ka_Curve', [
head(16, 'Polynomial Regression · Chakka ka curve',
     'Chintu ne chakka maara. Ball pehle upar gayi, phir neeche aayi: raasta ek **golai** hai. Seedhi line bolti hai ball upar hi jaati rahegi, seedha chaand pe. Trick: doori ko **x** bolo aur ek naya feature banao **x²** (x guna x). Door jaate jaate x² bahut bada ho jaata hai aur line ko neeche kheench ke mod deta hai. **y = ax² + bx + c**. Par degree zyada daali toh line har dot ke peeche bhaagti hai: **overfitting** (ratta).',
     '- Dekhna ki seedhi line chakke ka raasta kyun nahi pakad sakti\n- x² ek naya column hai: model wahi purana guna-jod karta hai\n- PolynomialFeatures se x², x³ banana\n- Model ka khud a, b, c seekhna\n- Degree 15 = overfitting: purane data pe perfect, naye chakke pe bakwaas'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error"""),
('md', "## Step 2: Chintu ka chakka\nCamera ne ball ki jagah har thodi doori pe note ki. x = ball kitni door gayi (metre), y = kitni upar (metre). Asli camera thoda hilta hai, isliye thoda shor (noise) bhi hai."),
('code', """rng = np.random.default_rng(16)
doori = np.linspace(0, 80, 20)                      # 0 se 80 metre
unchai = 1 + 0.9 * doori - 0.011 * doori**2         # ball ka asli raasta
unchai = unchai + rng.normal(0, 1.2, doori.size)    # camera ka thoda shor

plt.scatter(doori, unchai, color="black")
plt.xlabel("doori (x)"); plt.ylabel("unchai (y)"); plt.title("Chintu ka chakka"); plt.grid(True); plt.show()"""),
('md', "Dots seedhe nahi, mud rahe hain: pehle upar, phir neeche."),
('md', "## Step 3: Seedhi line maar ke dekh"),
('code', """X = doori.reshape(-1, 1)
seedhi = LinearRegression().fit(X, unchai)

aage = np.linspace(0, 120, 200).reshape(-1, 1)     # thoda aage tak bhi dekh
plt.scatter(doori, unchai, color="black")
plt.plot(aage, seedhi.predict(aage), color="crimson", label="seedhi line")
plt.xlabel("doori (x)"); plt.ylabel("unchai (y)"); plt.legend(); plt.grid(True); plt.show()
print("Seedhi line ki galti (MSE):", round(mean_squared_error(unchai, seedhi.predict(X)), 1))"""),
('md', "Line na upar jaati, na neeche aati. Golai pakad hi nahi sakti."),
('md', "## Step 4: Trick, naya feature x²\nx² matlab x guna x. Chhoti doori pe chhota, badi doori pe bahut bada."),
('code', """for x in [2, 10, 40, 80]:
    print(f"x = {x:>2}  ->  x² = {x * x}")"""),
('md', "Ab data mein do column ho gaye: **x** aur **x²**. Model ke liye ye bas ek naya feature hai."),
('code', """X2 = np.column_stack([doori, doori**2])
print("pehli 4 rows (x, x²):")
print(X2[:4].round(1))"""),
('md', "## Step 5: Wahi purana LinearRegression, bas x² ke saath"),
('code', """mudi = LinearRegression().fit(X2, unchai)
a, b, c = mudi.coef_[1], mudi.coef_[0], mudi.intercept_
print(f"a (x² ka number) = {a:.4f}   <- minus hai, isliye neeche kheenchta")
print(f"b (x ka number)  = {b:.3f}")
print(f"c (shuru ki unchai) = {c:.2f}")
print(f"\\ny = {a:.4f}·x² + {b:.3f}·x + {c:.2f}")"""),
('md', "Model ne khud a, b, c dhoondh liye. Humne bas data diya. 🤖"),
('code', """xs = np.linspace(0, 85, 200)
plt.scatter(doori, unchai, color="black")
plt.plot(xs, seedhi.predict(xs.reshape(-1, 1)), color="crimson", label="seedhi line")
plt.plot(xs, a * xs**2 + b * xs + c, color="goldenrod", linewidth=3, label="x² wali (mudi hui)")
plt.xlabel("doori (x)"); plt.ylabel("unchai (y)"); plt.legend(); plt.grid(True); plt.show()
print("Mudi hui line ki galti (MSE):", round(mean_squared_error(unchai, mudi.predict(X2)), 1))"""),
('md', "## Step 6: Shortcut, PolynomialFeatures\nx², x³ khud banana nahi padta. `PolynomialFeatures(degree=2)` bana deta hai. **Degree = sabse badi power.**"),
('code', """model2 = make_pipeline(PolynomialFeatures(degree=2), LinearRegression()).fit(X, unchai)
print("Degree 2 ki galti:", round(mean_squared_error(unchai, model2.predict(X)), 1))"""),
('md', "## Step 7: Lalach, degree 15\nDegree badha do, curve aur accha baithega na? Dekh."),
('code', """model15 = make_pipeline(PolynomialFeatures(degree=15), LinearRegression()).fit(X / 80, unchai)

xs = np.linspace(0, 80, 400)
plt.scatter(doori, unchai, color="black", zorder=3)
plt.plot(xs, model2.predict(xs.reshape(-1, 1)), color="goldenrod", linewidth=3, label="degree 2")
plt.plot(xs, model15.predict(xs.reshape(-1, 1) / 80), color="crimson", label="degree 15")
plt.ylim(-10, 30); plt.xlabel("doori (x)"); plt.ylabel("unchai (y)"); plt.legend(); plt.grid(True); plt.show()"""),
('md', "Degree 15 wali line har dot ke peeche bhaagti hai, jhaant ke baal jaisi ghoom rahi hai. 😂"),
('md', "## Step 8: Naya chakka aaya\nPurane data pe galti dekho, phir ek naye chakke pe."),
('code', """naya_x = np.linspace(2, 78, 15)
naya_y = 1 + 0.9 * naya_x - 0.011 * naya_x**2 + rng.normal(0, 1.2, naya_x.size)

for naam, m, scale in [("degree 2 ", model2, 1), ("degree 15", model15, 80)]:
    purana = mean_squared_error(unchai, m.predict(X / scale))
    naya = mean_squared_error(naya_y, m.predict(naya_x.reshape(-1, 1) / scale))
    print(f"{naam}:  purane data pe galti = {purana:6.2f}   naye chakke pe galti = {naya:8.2f}")"""),
('md', "Degree 15 purane data pe zyada perfect hai, par naye chakke pe zyada galat. Yahi **overfitting** hai: ratta maara, samjha kuch nahi. 📖"),
('md', """## Try karo 💪
1. Step 2 mein shor `1.2` se `5` kar de. Degree 2 aur degree 15 ka farak aur bada hota hai?
2. Step 7 mein degree 3, 5, 8 try kar. Kab se line lehrana shuru karti hai?
3. Step 2 mein raasta `0.002 * doori**3` jod ke S jaisa bana de. Ab degree 2 kaafi hai ya 3 chahiye?"""),
('md', END[1].format('Seedhi line golai nahi pakad sakti. x² ek naya feature hai jo door jaake bada hota hai aur line ko mod deta hai: y = ax² + bx + c. Do mod ho toh x³. Sabse badi power = degree. Degree zyada = overfitting (ratta).', 'Regularization (Ridge / Lasso)')),
])
build('ML17_Regularization_Ridge_Lasso_Overacting_Weights_ko_Saza', [
head(17, 'Regularization · Ridge aur Lasso',
     'Kabhi socha hai, jis din tu **lucky laal chaddi** pehenta hai, usi din India jeetti hai? Lalit ka model India ki jeet predict karta hai aur **50 cheezein** dekhta hai: Kohli ka form, toss, par saath mein laal chaddi, sofe ki side, samosa bhi. Har cheez ko ek number milta hai = **weight = model ka bharosa**. Ittefaq se chaddi ko bhi bada number mil gaya: purane match pe perfect, naye match pe bakwaas = **overfitting**. Ilaaj: har number pe **fine**. **Loss + λ × penalty**. **Ridge (L2)** = sab numbers thode chhote. **Lasso (L1)** = bekaar cheez seedha **zero**.',
     '- 50 cheezon (sirf 2 kaam ki) wala match data banana\n- Normal LinearRegression ka overfitting dekhna\n- Ridge (L2): sab numbers chhote, koi zero nahi\n- Lasso (L1): chaddi, sofa, samosa exactly zero\n- λ (sklearn mein `alpha`) = fine kitna bhaari'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error"""),
('md', "## Step 2: Lalit ka match data, 50 cheezein\nHar row = ek match. Target = India kitne run se jeeti (minus = haari).\nSirf 2 cheezein asli wajah hain: **Kohli ka form** aur **toss**. Baaki 48 (laal chaddi, sofe ki side, samosa, ...) bas ittefaq hain. Match bhi kam hain: sirf 60."),
('code', """rng = np.random.default_rng(17)
n = 60
kohli_form = rng.normal(0, 1, n)             # Kohli kitne form mein (scaled)
toss = rng.normal(0, 1, n)                   # toss ka faayda (scaled)
bakwaas = rng.normal(0, 1, (n, 48))          # laal chaddi, sofe ki side, samosa, ... (48 ittefaq)

kismat = rng.normal(0, 12, n)                # match ki kismat (koi wajah nahi)
jeet = 10 + 25 * kohli_form + 6 * toss + kismat   # asli jeet (runs): sirf Kohli aur toss se

# ittefaq: purane 36 match mein jis din kismat achhi thi, usi din Lalit ne chaddi pehni thi 😂
bakwaas[:36, 0] = 0.3 * kismat[:36] / 12 + rng.normal(0, 0.9, 36)

X = np.column_stack([kohli_form, toss, bakwaas])
naam = ["kohli_form", "toss", "laal_chaddi", "sofe_ki_side", "samosa"] + [f"bakwaas_{i}" for i in range(4, 49)]
print("X ka shape:", X.shape, " -> 60 match, 50 cheezein")

X_train, X_test, y_train, y_test = X[:36], X[36:], jeet[:36], jeet[36:]   # pehle 36 = purane match, baaki 24 = naye
sc = StandardScaler().fit(X_train)
X_train, X_test = sc.transform(X_train), sc.transform(X_test)
print("purane match (train):", len(X_train), "  naye match (test):", len(X_test))"""),
('md', "## Step 3: Normal model, bina fine\nPurane match (train) pe galti dekh, phir naye match (test) pe."),
('code', """normal = LinearRegression().fit(X_train, y_train)

def galti(m):
    return mean_squared_error(y_train, m.predict(X_train)), mean_squared_error(y_test, m.predict(X_test))

def bharosa(m):
    for i in range(5):
        print(f"   {naam[i]:<13} weight = {m.coef_[i]:7.2f}")

tr, te = galti(normal)
print(f"Normal:  purane match pe galti = {tr:7.1f}   naye match pe galti = {te:7.1f}")
bharosa(normal)"""),
('md', "Purane match pe ekdum perfect (ratta maara), naye pe bakwaas. Chaddi, sofa, samosa ko bhi weight mil gaya. Yahi **overfitting** hai."),
('md', "## Step 4: Ridge (L2), sab thode chhote ✂️\n`alpha` hi **λ** hai: fine kitna bhaari."),
('code', """ridge = Ridge(alpha=10).fit(X_train, y_train)
tr, te = galti(ridge)
print(f"Ridge:   purane match pe galti = {tr:7.1f}   naye match pe galti = {te:7.1f}")
bharosa(ridge)
print("Ridge mein kitne weights exactly zero:", int(np.sum(ridge.coef_ == 0)))"""),
('md', "Sab chhote hue, chaddi ka bhi, Kohli ka bhi. Par zero koi nahi."),
('md', "## Step 5: Lasso (L1), bekaar = seedha zero 🤠"),
('code', """lasso = Lasso(alpha=4).fit(X_train, y_train)
tr, te = galti(lasso)
print(f"Lasso:   purane match pe galti = {tr:7.1f}   naye match pe galti = {te:7.1f}")
bharosa(lasso)
print("Lasso mein kitne weights exactly zero:", int(np.sum(lasso.coef_ == 0)), "/ 50")
print("Lasso ne ye cheezein rakhi:", [naam[i] for i in np.flatnonzero(lasso.coef_)])"""),
('md', "Chaddi zero, sofa zero, samosa zero, sab bahar. Bacha Kohli aur toss. 🏏"),
('md', "## Step 6: Teeno ke weights ek saath dekh\nHara = asli wajah (Kohli, toss), laal = ittefaq (chaddi, sofa, samosa, ...)."),
('code', """rang = ["green", "green"] + ["crimson"] * 48
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for a, (t, m) in zip(ax, [("Normal (bina fine)", normal), ("Ridge (L2): sab chhote", ridge), ("Lasso (L1): bakwaas = 0", lasso)]):
    a.bar(range(50), m.coef_, color=rang)
    a.set_title(t); a.axhline(0, color="black", linewidth=0.8)
ax[-1].set_xlabel("cheez number (0 = Kohli ka form, 1 = toss, 2 = laal chaddi, ...)")
plt.tight_layout(); plt.show()"""),
('md', "## Step 7: λ = fine kitna bhaari\nFine bahut bhaari kar diya toh model Kohli ko bhi zero kar deta hai."),
('code', """for alpha in [0.01, 0.5, 2, 4, 30]:
    m = Lasso(alpha=alpha, max_iter=10000).fit(X_train, y_train)
    tr, te = galti(m)
    print(f"alpha (λ) = {alpha:>5}:  zero weights = {int(np.sum(m.coef_ == 0)):>2}/50   Kohli ka weight = {m.coef_[0]:6.2f}   naye match pe galti = {te:7.1f}")"""),
('md', "Chhota λ: fine halka, chaddi bachi rehti hai. Bahut bada λ: Kohli bhi zero, model andha. **Beech ka rakh.**"),
('md', "## Try karo 🧪\n1. Ridge mein `alpha` ko 0.1, 100, 1000 karke dekh: chaddi aur Kohli ke weights kitne chhote hote hain?\n2. Lasso mein `alpha` ko `0.5` kar: kitni bakwaas cheezein wapas aa gayi?\n3. `n = 60` ko `n = 600` kar (zyada match): normal model ka overfitting kam hua?"),
('md', END[1].format('Har cheez ka number = weight = model ka bharosa. Ittefaq ko bada number = overfitting. Regularization har number pe fine lagata hai: **Loss + λ × penalty**. Ridge (L2) sab numbers chhote karta hai, Lasso (L1) bekaar wale seedha zero. λ na bahut chhota, na bahut bada.', 'R² Score')),
])
build('ML18_R2_Score_Model_ka_Report_Card', [
head(18, 'R² Score · Model ka report card',
     'Kahat Kabeer sansaar mein bhaanti bhaanti ke log, kuch thode, kuch zyada, kuch ati madarchod. Model bhi aise hi hote hain. Bimla aunty ka model mohalle ke har bacche ke marks batata hai. Chintu ne kuch nahi padha, toh har bacche ke liye ek hi **tukka** maarta hai: class ka average. Chintu ki saari galti = **SS total**, model ki galti = **SS residual**. **R² = 1 − SSres / SStot** = model Chintu ke tukke se kitna behtar. **1** = topper, **0** = model bhi tukka, **negative** = tukke se bhi ghatiya.',
     '- Chintu ka tukka (average) aur uski galti: SS total\n- Aunty ka model (LinearRegression) aur uski galti: SS residual\n- R² khud haath se nikaalna, phir `r2_score` se match karna\n- Teen report card: R² = 1, R² = 0, R² negative'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score"""),
('md', "## Step 2: Mohalle ke bacche\nHar bacche ke **padhai ke ghante** aur uske **marks**. Zyada padhai, zyada marks, par thoda upar neeche bhi."),
('code', """rng = np.random.default_rng(18)
ghante = rng.uniform(0, 8, 40).round(1)                              # roz kitne ghante padha
marks = np.clip(25 + 8 * ghante + rng.normal(0, 7, 40), 0, 100).round()  # asli marks

print("pehle 5 bacche:")
for g, m in zip(ghante[:5], marks[:5]):
    print(f"   {g:>3} ghante  ->  {m:>3.0f} marks")"""),
('md', "## Step 3: Chintu ka tukka 🎯\nChintu ne kuch nahi padha. Woh har bacche ke liye ek hi number bolta hai: **class ka average**."),
('code', """tukka = marks.mean()
print(f"Chintu ka tukka (sabke liye): {tukka:.1f}")

# galti ko square karke jodte hain, taaki minus wali galti plus wali ko cancel na kare
ss_total = np.sum((marks - tukka) ** 2)
print(f"Chintu ki saari galti (SS total): {ss_total:,.0f}")"""),
('md', "## Step 4: Aunty ka model 🤖\nYe har bacche ke ghante dekh ke **alag number** batata hai."),
('code', """X = ghante.reshape(-1, 1)
model = LinearRegression().fit(X, marks)
andaza = model.predict(X)

ss_residual = np.sum((marks - andaza) ** 2)
print(f"Aunty ke model ki saari galti (SS residual): {ss_residual:,.0f}")"""),
('md', "## Step 5: R² nikaal\n**R² = 1 − SS residual / SS total** = model Chintu ke tukke se kitna behtar hai."),
('code', """r2_haath = 1 - ss_residual / ss_total
print(f"R² (haath se):      {r2_haath:.3f}")
print(f"R² (r2_score se):   {r2_score(marks, andaza):.3f}")
print(f"Report card: {r2_haath * 100:.0f} / 100")
print(f"Matlab marks ke upar neeche ka {r2_haath * 100:.0f}% model ne samjha (variance explained)")"""),
('md', "## Step 6: Dono ki galti dekh\nLaal = Chintu ki galti, hara = model ki galti."),
('code', """fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
order = np.argsort(ghante)
for a, (naam, pred, rang) in zip(ax, [("Chintu ka tukka", np.full_like(marks, tukka), "crimson"), ("Aunty ka model", andaza, "green")]):
    a.vlines(ghante, marks, pred, color=rang, alpha=0.6)
    a.scatter(ghante, marks, color="black", zorder=3)
    a.plot(ghante[order], pred[order], color=rang, linewidth=3)
    a.set_title(naam); a.set_xlabel("padhai ke ghante"); a.grid(True)
ax[0].set_ylabel("marks")
plt.tight_layout(); plt.show()"""),
('md', "## Step 7: Teen report card\n- Galti zero → R² = **1** (topper)\n- Model bhi tukka maare → R² = **0**\n- Model ulta chale → R² **negative** (ati madarchod 🤡)"),
('code', """topper = marks.copy()                      # har bacche ka ekdum sahi number
chintu_jaisa = np.full_like(marks, tukka)  # model bhi average hi bole
ulta = 2 * tukka - andaza                  # zyada padhai = kam marks, ulta model

for naam, pred in [("Topper model     ", topper), ("Tukka model      ", chintu_jaisa), ("Ulta model       ", ulta)]:
    print(f"{naam} R² = {r2_score(marks, pred):6.2f}")"""),
('md', "## Try karo 🧪\n1. Step 2 mein shor `7` ko `25` kar de. R² kam hua?\n2. Step 2 mein shor `7` ko `1` kar de. R² 1 ke kitne paas gaya?\n3. Apna ek model bana: har bacche ko `70` bol. Uska R² kya aaya, aur kyun?"),
('md', END[1].format('Model ko number dene ke liye usse Chintu ke tukke (average) se compare karo. **R² = 1 − SS residual / SS total**. 1 = perfect, 0 = average jitna bekaar, negative = average se bhi ghatiya. R² batata hai marks ke upar neeche ka kitna hissa model ne samjha (variance explained).', 'Classification vs Regression')),
])
build('ML19_Classification_vs_Regression_Crush_ka_Reply', [
head(19, 'Classification vs Regression · Crush ka reply',
     'Chintu ne crush ko "Hi" bheja aur raat bhar phone ghoora. Bhai ne kaha: pehle decide kar, jawaab mein **number** chahiye ya **category**. "Reply **kitne minute** mein aayega?" ka jawaab ek number hai, 2 bhi, 7.5 bhi, toh **regression**. "Reply karegi, seen pe chhodegi, ya block?" ka jawaab ek dabba hai, toh **classification**, aur har dabba ek **class**. Same data, bas sawaal badla, aur model badal gaya.',
     '- Ek hi data se do sawaal: kitne minute (number) aur kaunsa dabba (class)\n- `LinearRegression` se number, `LogisticRegression` se class\n- Dono ko check karne ka tareeka alag kyun hota hai\n- "Aadha block" kyun nahi hota: class ko number samajhne ki galti\n- Exam wala khel: marks vs pass / fail'),
('md', "## Step 1: Tools import kar"),
('code', """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, accuracy_score"""),
('md', "## Step 2: Mohalle ke 300 ladkon ki chat 📱\nYe data humne khud banaya hai (asli chat nahi hai). Har ladke ke baare mein do cheezein pata hain:\n- `mazaak`: message kitna funny tha, 0 se 10\n- `hi_count`: bina reply ke kitni baar \"Hi\" bhej chuka hai\n\nAur do jawaab:\n- `minute`: usne **kitne minute** mein message pe kuch kiya\n- `kya_hua`: usne **kya** kiya (reply / seen / block)"),
('code', """rng = np.random.default_rng(19)
n = 300
mazaak = rng.uniform(0, 10, n).round(1)
hi_count = rng.integers(1, 11, n)

# jawaab 1: kitne minute (number)
minute = np.clip(40 - 3 * mazaak + 2.5 * hi_count + rng.normal(0, 4, n), 0.5, None).round(1)

# jawaab 2: kya hua (class)
mood = mazaak - hi_count + rng.normal(0, 1, n)
kya_hua = np.where(mood > 1, "reply", np.where(mood > -4, "seen", "block"))

data = pd.DataFrame({"mazaak": mazaak, "hi_count": hi_count, "minute": minute, "kya_hua": kya_hua})
print(data["kya_hua"].value_counts(), "\\n")
data.head()"""),
('md', "## Step 3: Data ko do hisson mein baant\nTrain pe model seekhega, test pe uska exam hoga. Dono sawaalon ke liye **wahi** ladke."),
('code', """X = data[["mazaak", "hi_count"]]
X_train, X_test, min_train, min_test, cls_train, cls_test = train_test_split(
    X, data["minute"], data["kya_hua"], test_size=0.25, random_state=19)
print("train:", len(X_train), " test:", len(X_test))"""),
('md', "## Step 4: Sawaal 1, kitne minute? 📏 → Regression\nJawaab ek number hai, chhota bada kuch bhi."),
('code', """reg = LinearRegression().fit(X_train, min_train)

chintu = pd.DataFrame({"mazaak": [1.0], "hi_count": [9]})   # mazaak zero, Hi nau baar
print(f"Chintu ke message pe kuch hoga: {reg.predict(chintu)[0]:.1f} minute mein")

galti = mean_absolute_error(min_test, reg.predict(X_test))
print(f"Model average mein {galti:.1f} minute se galat hota hai")"""),
('md', "## Step 5: Sawaal 2, kya karegi? 📦 → Classification\nJawaab teen dabbon mein se ek. Har dabba ek **class** hai."),
('code', """clf = LogisticRegression(max_iter=1000).fit(X_train, cls_train)

print("Classes (dabbe):", list(clf.classes_))
print("Chintu ki class:", clf.predict(chintu)[0], "\\n")
for c, p in zip(clf.classes_, clf.predict_proba(chintu)[0]):
    print(f"   {c:<6} {p * 100:5.1f}%")

sahi = accuracy_score(cls_test, clf.predict(X_test))
print(f"\\nTest mein {sahi * 100:.0f}% ladkon ka dabba sahi bataya")"""),
('md', "**Dhyan de:** regression ko hum **kitne minute se galat** pe check karte hain, classification ko **kitne % sahi** pe. Jawaab ka type badla toh number dene ka tareeka bhi badla.\n\n`LogisticRegression` ke naam mein regression hai, par kaam classification ka karta hai. Uski kahani agle episode mein."),
('md', "## Step 6: Dono ko dekh\nLeft mein rang ek se doosre mein **dheere dheere** badalta hai (number). Right mein **seedhi deewar** hai (class)."),
('code', """gx, gy = np.meshgrid(np.linspace(0, 10, 200), np.linspace(1, 10, 200))
grid = pd.DataFrame({"mazaak": gx.ravel(), "hi_count": gy.ravel()})
rang = {"reply": "tab:green", "seen": "tab:blue", "block": "tab:red"}
number_of = {"reply": 0, "seen": 1, "block": 2}

fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
m = ax[0].contourf(gx, gy, reg.predict(grid).reshape(gx.shape), levels=40, cmap="viridis")
fig.colorbar(m, ax=ax[0], label="kitne minute")
ax[0].set_title("Regression = NUMBER")

z = pd.Series(clf.predict(grid)).map(number_of).to_numpy().reshape(gx.shape)
ax[1].contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5, 2.5], colors=list(rang.values()), alpha=0.25)
for c, col in rang.items():
    d = data[data["kya_hua"] == c]
    ax[1].scatter(d["mazaak"], d["hi_count"], color=col, s=18, label=c)
ax[1].legend(); ax[1].set_title("Classification = CLASS")
for a in ax: a.set_xlabel("message kitna funny (mazaak)")
ax[0].set_ylabel("kitni baar Hi bheja")
plt.tight_layout(); plt.show()"""),
('md', "## Step 7: \"Aadha block\" wali galti 🚫\nKoi chutiya dabbon ko number de de: reply = 0, seen = 1, block = 2, aur upar se regression laga de. Dekh kya hota hai."),
('code', """galat = LinearRegression().fit(X_train, cls_train.map(number_of))
print("Regression bolta hai:", galat.predict(X_test.head(5)).round(2))
print("Sahi model bolta hai:", list(clf.predict(X_test.head(5))))
print("\\nDashamlav wala dabba kaunsa hota hai? Koi nahi. Aadha block thodi na hota hai.")"""),
('md', "## Step 8: Exam wahi, sawaal badla 📝\nEk hi `ghante` se dono sawaal pooch."),
('code', """ghante = rng.uniform(0, 8, 200).reshape(-1, 1)
marks = np.clip(10 + 9 * ghante.ravel() + rng.normal(0, 8, 200), 0, 100)
result = np.where(marks >= 33, "pass", "fail")

kitne = LinearRegression().fit(ghante, marks)
kya = LogisticRegression().fit(ghante, result)

for g in (1, 3, 6):
    print(f"{g} ghante padha ->  marks: {kitne.predict([[g]])[0]:5.1f}   result: {kya.predict([[g]])[0]}")"""),
('md', "## Try karo 🧪\n1. Step 4 mein Chintu ka `hi_count` `1` aur `mazaak` `9` kar de. Minute aur class dono kaise badle?\n2. In mein se kaunsa regression hai, kaunsa classification: kal ka temperature, kal baarish hogi ya nahi, ghar ka daam, email spam hai ya nahi?\n3. Step 8 mein pass ka number `33` se `60` kar de. Kaunsa model badla, aur kaunsa wahi raha?"),
('md', END[1].format('Pehle sawaal dekh. Jawaab **number** hai (kitne minute, kitna daam, kitne marks) toh **regression**. Jawaab **dabba / class** hai (reply ya block, spam ya nahi, pass ya fail) toh **classification**. Data wahi reh sakta hai, sawaal badalte hi model badal jaata hai.', 'Logistic Regression')),
])
print('built', len(list(OUT.glob('*.ipynb'))), 'notebooks in', OUT)
