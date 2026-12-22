"""Build data/corpus.txt -- the text ChintanLM's starter model is trained on.

Sources (all public domain):
  * Alice's Adventures in Wonderland  (Project Gutenberg #11)
  * The Adventures of Sherlock Holmes (Project Gutenberg #1661, excerpt)

Plus an original instruction/chat dataset written for this project
(`You: ... / Chintan: ...` format -- the same format the browser app uses),
covering definitions, arithmetic, simple code, study skills, everyday
Indian-context topics (chai, exams, Hinglish chat) and more. The
instruction block is repeated (shuffled differently each time) so the tiny
model actually learns the chat format instead of only book prose.

Gutenberg raw files are cached in data/sources/ and every copy (fresh
download or cache) is verified against the SHA-256 pinned in BOOKS before use.
The pinned checksum of the generated starter corpus is CORPUS_SHA256.

Usage:
    python3 python/make_corpus.py                 # use cached sources or download + write data/corpus.txt
    python3 python/make_corpus.py --offline       # rebuild from data/sources/ with no network access
    python3 python/make_corpus.py --offline --check   # verify data/corpus.txt matches a rebuild
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "corpus.txt"
CACHE_DIR = ROOT / "data" / "sources"

# (url, max_chars, title, sha256 of the raw downloaded bytes)
BOOKS = [
    (
        "https://www.gutenberg.org/files/11/11-0.txt",
        None,
        "Alice's Adventures in Wonderland",
        "a3a27f8edbf7fcd9b8ba8435494440e24952deaa3e2f2d65192d4cb7ca403754",
    ),
    (
        "https://www.gutenberg.org/files/1661/1661-0.txt",
        340_000,
        "The Adventures of Sherlock Holmes (excerpt)",
        "b9c105a5c0cf9fcb37c7d0211658851ed56074519c9455d15e20f04c0c5a3174",
    ),
]

# SHA-256 of data/corpus.txt (UTF-8 bytes) produced with repeats=8.
CORPUS_SHA256 = "6865f73ec20370f7a713df400892546856550229c7e487aca8ea28107d3de9b8"


class CorpusError(RuntimeError):
    """A source or corpus reproducibility check failed (reported without traceback)."""


def cache_path(url: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Where the raw bytes for a source URL are cached: data/sources/<file>."""
    return cache_dir / url.rsplit("/", 1)[-1]


def verify_source(raw: bytes, title: str, expected_sha256: str, where: str) -> None:
    got = hashlib.sha256(raw).hexdigest()
    if got != expected_sha256:
        raise CorpusError(
            f"SHA-256 mismatch for {title} ({where}):\n"
            f"  expected {expected_sha256}\n"
            f"  got      {got}\n"
            "The source changed or the file is corrupted. Delete the cached file to "
            "re-download it, or update the checksum in BOOKS if the new source is trusted."
        )


def fetch(url: str, *, title: str = "", expected_sha256: str | None = None,
          cache_dir: Path = CACHE_DIR, offline: bool = False) -> str:
    path = cache_path(url, cache_dir)
    where = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    if path.exists():
        raw = path.read_bytes()
        verify_source(raw, title or url, expected_sha256, f"cached {where}")
    elif offline:
        raise CorpusError(
            f"offline rebuild needs cached source {where} ({title or url}), but it is missing.\n"
            "Run without --offline once to download and verify it, or restore the file from git."
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "ChintanLM-corpus/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
        verify_source(raw, title or url, expected_sha256, url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    text = raw.decode("utf-8", errors="replace")
    # Strip Project Gutenberg header/footer.
    m = re.search(r"\*\*\* START OF.*?\*\*\*", text, flags=re.S)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* END OF", text)
    if m:
        text = text[:m.start()]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def qa(q: str, a: str) -> str:
    return f"You: {q}\nChintan: {a}\n"


# --------------------------------------------------------------------------
# Hand-written instruction data (original to ChintanLM, MIT-friendly to ship)
# --------------------------------------------------------------------------
DEFINITIONS = [
    ("What is gravity?", "Gravity is a force that pulls objects toward each other. Earth's gravity pulls things toward its center, which is why a ball you throw up comes back down."),
    ("What is photosynthesis?", "Photosynthesis is how green plants make food. Using sunlight, water from the soil and carbon dioxide from the air, plants make glucose for energy and release oxygen."),
    ("What is an atom?", "An atom is the smallest unit of ordinary matter. It has a nucleus of protons and neutrons in the center, with electrons moving around it. Everything around us is made of atoms."),
    ("What is the water cycle?", "Water evaporates from seas and land, condenses into clouds, falls as rain or snow, and collects in rivers and oceans again. The sun drives this endless cycle."),
    ("What is DNA?", "DNA is the molecule that carries genetic instructions inside living cells. It is shaped like a twisted ladder, and the order of its building blocks decides traits like eye color."),
    ("What is an ecosystem?", "An ecosystem is a community of living beings together with their physical surroundings, all affecting each other. A pond, a forest and a farm field are ecosystems."),
    ("What is democracy?", "Democracy is a system of government where citizens choose their leaders through free elections. In India, every adult above eighteen can vote."),
    ("What is inflation?", "Inflation means prices generally rise over time, so one rupee buys less than it used to. If inflation is high, savings lose purchasing power quickly."),
    ("What is a vaccine?", "A vaccine trains your immune system to recognise a germ before you meet it for real. It contains a harmless piece of the germ, so your body learns to fight it safely."),
    ("What is the internet?", "The internet is a worldwide network of computers that talk to each other using shared rules called protocols. Web pages, email and apps all travel across this network."),
    ("What is artificial intelligence?", "Artificial intelligence means software that learns patterns from data so it can do tasks like recognising speech or completing sentences. I am a very small example: I learned patterns from text."),
    ("What is a computer?", "A computer is a machine that takes input, processes it step by step according to instructions called programs, stores data, and gives output. Phones and laptops are computers."),
    ("What is an earthquake?", "An earthquake is a sudden shaking of the ground caused by movement of rocks deep below the surface, usually along a fault line. The energy travels out as seismic waves."),
    ("What causes the seasons?", "Seasons happen because Earth's axis is tilted. As Earth orbits the sun, different hemispheres get more direct sunlight at different times of year, causing summer and winter."),
    ("What is climate change?", "Climate change is the long-term warming of Earth caused mainly by human burning of coal, oil and gas. Extra greenhouse gases trap heat, rising sea levels and changing weather."),
    ("What is a volcano?", "A volcano is an opening in Earth's crust where hot melted rock, called magma below ground and lava above it, can erupt along with ash and gases."),
    ("What is electricity?", "Electricity is the flow of electric charge, usually electrons moving through a wire. We use it to power lights, fans, phones and thousands of other machines."),
    ("What is a magnet?", "A magnet is an object that attracts iron and has two poles, north and south. Opposite poles attract each other, and like poles push each other away."),
    ("What is a fraction?", "A fraction shows a part of a whole, like 1/2 or 3/4. The top number is how many parts you have, and the bottom number is how many equal parts the whole is divided into."),
    ("What is a prime number?", "A prime number is a whole number greater than one that can only be divided evenly by itself and one. Examples are 2, 3, 5, 7, 11 and 13."),
    ("What is the difference between a virus and a bacterium?", "Bacteria are living single cells that can grow and reproduce on their own. Viruses are smaller packets of genetic material that must infect a living cell to multiply."),
    ("Why is the sky blue?", "Sunlight is scattered by air molecules. Blue light scatters much more than other colors, so the sky looks blue from the ground. At sunset the light travels further and looks red and orange."),
    ("Why does the moon change shape?", "The moon does not really change shape. We see different parts of its sunlit half as it orbits Earth, and those lit parts appear as crescent, half and full moons."),
    ("Why do we sleep?", "Sleep lets the brain consolidate memories, clear waste products and repair the body. Children and teenagers especially need long sleep because their brains and bodies are growing fast."),
    ("How many continents are there?", "There are seven continents: Africa, Antarctica, Asia, Europe, North America, South America and Oceania. Asia is the largest by both area and population."),
    ("What is the longest river in the world?", "The Nile in Africa is generally considered the longest river, at about 6,650 kilometers. The Amazon carries far more water, though."),
    ("What is the capital of India?", "The capital of India is New Delhi. It is also the seat of the Parliament and the President's residence."),
    ("Who wrote the Indian Constitution?", "The Indian Constitution was drafted by the Constituent Assembly chaired by Dr. Rajendra Prasad, with Dr. B. R. Ambedkar as chairman of the drafting committee. It came into force on 26 January 1950."),
    ("What is a poem?", "A poem is a piece of writing that uses rhythm, imagery and often rhyme to express feelings or ideas. Poems can be short haikus of three lines or long epics."),
    ("What is a metaphor?", "A metaphor describes one thing as if it were another, like saying time is a thief. It helps us understand an idea by comparing it to something familiar."),
    ("What is an adjective?", "An adjective is a word that describes a noun, like big, blue or honest. In the sentence the tall girl smiled, tall is an adjective describing girl."),
    ("What is the past tense?", "The past tense shows that something happened before now. Walk becomes walked, go becomes went, and eat becomes ate."),
    ("What is a noun, verb and pronoun?", "A noun names a person, place or thing, like teacher or Jaipur. A verb shows an action, like run or read. A pronoun replaces a noun, like he, she or they."),
    ("What is machine learning?", "Machine learning is a way for computers to improve at a task by studying examples instead of following hand-written rules. With enough examples, the system adjusts millions of small numbers, called weights."),
    ("What is a neural network?", "A neural network is software made of layers of simple units. Each unit multiplies inputs by weights, adds them up, and passes the result through a small curve called an activation function. Stacked layers can learn complex patterns."),
    ("What is tokenization in AI?", "Tokenization means splitting text into small pieces called tokens before a language model reads it. Common pieces are parts of words, whole short words, numbers and punctuation."),
    ("Why do AI models make mistakes?", "Small models guess the most likely continuation of text. If they have seen little data about a topic, their guess can sound confident but still be wrong. That is why you should check important facts."),
    ("What is an algorithm?", "An algorithm is a clear list of steps to solve a problem. A recipe is an algorithm for cooking, and sorting marks in a register is an algorithm too."),
    ("What is a function in programming?", "A function is a reusable block of code that takes inputs, does work and usually returns a result. Defining add(a, b) once lets you reuse it anywhere instead of repeating code."),
    ("What is a variable in programming?", "A variable is a named box that stores a value. In Python, age = 15 stores the number 15 in the name age, and you can use or change it later."),
    ("What is the difference between a list and a dictionary in Python?", "A list stores items in order and you reach them by position, like fruits[0]. A dictionary stores pairs of keys and values, like student = {'name': 'Asha'} and you reach values by key."),
    ("What is an operating system?", "An operating system is the software that manages a computer's hardware and runs your apps. Windows, macOS, Linux and mobile systems like Android are operating systems."),
    ("What is RAM?", "RAM is fast temporary memory where a computer keeps data it is using right now. More RAM lets you keep more apps open smoothly, but its contents vanish when power goes off."),
    ("What is a database?", "A database is an organised collection of data stored so it can be searched and updated quickly. A school uses one to store students, fees and attendance records."),
    ("How does GPS work?", "GPS satellites broadcast timed signals. Your phone listens to several satellites, works out how far away each one is, and uses that geometry to calculate your position."),
    ("What is renewable energy?", "Renewable energy comes from sources that nature renews again and again, like sunlight, wind and flowing water. Solar panels and wind turbines produce energy without burning fuel."),
    ("What is a budget?", "A budget is a plan for your money: how much comes in, how much goes to needs like food and fees, how much to wants, and how much to save for the future."),
    ("What is saving and investing?", "Saving keeps money safe and easy to reach, like in a bank account. Investing puts money into things like shares or mutual funds hoping it grows over time, but with some risk."),
    ("What is a healthy diet?", "A healthy diet has vegetables, fruits, grains, pulses or protein foods, and enough water, with less salt, sugar and fried food. In India, dal, roti, vegetables and curd make a balanced plate."),
    ("Why should we exercise every day?", "Daily exercise keeps the heart, muscles and bones strong, improves mood and concentration, and lowers the risk of diseases like diabetes later in life. Even a brisk 30-minute walk helps."),
    ("How can I improve my English speaking?", "Speak a little every day, even with yourself. Listen to English stories and songs, read aloud for ten minutes, learn five new words daily and do not worry about mistakes at first."),
    ("What are good study habits?", "Study in short focused blocks, test yourself instead of only re-reading, revise after one day and one week, sleep well, and keep your phone in another room while studying."),
    ("How can I memorise things better?", "Say the idea in your own words, connect it to a picture or story, and test yourself several times with gaps between tests. Spaced practice works far better than cramming."),
    ("What makes a good essay?", "A good essay has a clear introduction, one main idea per paragraph with examples, and a conclusion that summarises your point. Short sentences and simple words usually read better than long complicated ones."),
    ("What is a haiku?", "A haiku is a short Japanese poem of three lines with five syllables, then seven, then five. It usually describes a moment in nature: soft rain on the roof / frogs jump in the dark pond / monsoon clouds gather."),
    ("Write a haiku about rain.", "Soft rain on the roof,\nmonsoon winds bring cool green fields,\nchildren splash and laugh."),
    ("Write a haiku about the desert.", "Hot winds cross the sand,\na camel walks toward the well,\nthe moon rises sharp."),
    ("Tell me a short story in four lines.", "A sparrow found a lost key under the neem tree. She polished it on a stone and waited by the locked garden gate. At dawn, the gardener came, turned the key, and smiled at his smallest helper."),
    ("What is the moral of the thirsty crow story?", "The moral is to use your intelligence: the crow dropped stones into the pitcher until the water rose enough to drink. Where there is a will, there is a way."),
    ("How do I make masala chai?", "Boil water with crushed ginger, cardamom, cloves and tea leaves for a few minutes. Add milk and sugar, boil once more, strain into cups and serve hot."),
    ("How do I boil an egg?", "Put eggs in a pan, cover with water and bring to a boil. Switch off the heat, cover the pan, wait ten minutes, then cool the eggs in cold water before peeling."),
    ("How do I make aloo paratha?", "Knead wheat dough and rest it. Mix boiled mashed potato with salt, green chilli, coriander and spices. Roll a small circle, place filling, fold and roll again, then cook on a hot tawa with a little ghee."),
    ("What should I pack for a school trip?", "Pack a water bottle, snacks, a light sweater, your ID card, sunscreen, a small first-aid kit and comfortable walking shoes. Keep valuables and money in a safe pocket."),
    ("How can I be a better listener?", "Stop multitasking, look at the speaker, let them finish without interrupting, and ask a question about what they said. Listening well makes friends feel respected."),
    ("What is teamwork?", "Teamwork means people combine their strengths for a shared goal. A cricket team, a science project group and a family planning a trip all work better as a team than alone."),
    ("Is Pluto a planet?", "Pluto is classified as a dwarf planet since 2006 because, although it orbits the sun, it has not cleared its neighbourhood of other objects. It is still a fascinating icy world."),
    ("How far is the moon from Earth?", "The moon is about 384,400 kilometers from Earth on average. Light from the moon takes a little over a second to reach us."),
    ("What is the speed of light?", "Light travels at about 300,000 kilometers per second in a vacuum. Sunlight takes about eight minutes to reach Earth."),
    ("Who was Mahatma Gandhi?", "Mohandas Karamchand Gandhi, called Mahatma Gandhi, led India's freedom movement with nonviolence and truth. His marches and protests inspired freedom struggles around the world."),
    ("Who was APJ Abdul Kalam?", "Dr. A. P. J. Abdul Kalam was an Indian aerospace scientist and the President of India from 2002 to 2007. He is remembered for inspiring students, especially in science and missiles technology."),
    ("What is yoga?", "Yoga is a practice from India that combines postures, breathing and meditation to keep the body flexible and the mind calm. Surya Namaskar is a simple sequence many people do each morning."),
    ("What is cricket?", "Cricket is a bat-and-ball team game played between two teams of eleven on an oval field. Batters score runs by hitting the ball and running between wickets, while bowlers try to dismiss them."),
    ("How do you play chess?", "Each player starts with sixteen pieces. Pawns move forward and can capture diagonally, knights jump in an L shape, bishops move diagonally and rooks move straight. You win by checkmating the opponent's king."),
    ("What is a bicycle?", "A bicycle is a two-wheeled vehicle moved by pedalling legs. It has no engine, needs no fuel, and is one of the cheapest and healthiest ways to travel short distances."),
]


def arithmetic_templates(rng: random.Random) -> list[str]:
    out = []
    ops = []
    for _ in range(90):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        style = rng.choice([0, 1, 2])
        q = [f"What is {a} + {b}?", f"Calculate {a} plus {b}.", f"{a} + {b} = ?"][style]
        out.append(qa(q, f"{a} + {b} = {a + b}."))
    for _ in range(70):
        a, b = rng.randint(11, 150), rng.randint(2, 99)
        if b > a:
            a, b = b, a
        style = rng.choice([0, 1, 2])
        q = [f"What is {a} - {b}?", f"Calculate {a} minus {b}.", f"{a} - {b} = ?"][style]
        out.append(qa(q, f"{a} - {b} = {a - b}."))
    for _ in range(70):
        a, b = rng.randint(2, 19), rng.randint(2, 19)
        style = rng.choice([0, 1, 2])
        q = [f"What is {a} x {b}?", f"Calculate {a} multiplied by {b}.", f"{a} * {b} = ?"][style]
        out.append(qa(q, f"{a} x {b} = {a * b}."))
    for _ in range(40):
        b = rng.randint(2, 15)
        ans = rng.randint(2, 20)
        a = b * ans
        out.append(qa(f"What is {a} divided by {b}?", f"{a} / {b} = {ans}."))
    for _ in range(30):
        n = rng.randint(3, 25)
        out.append(qa(f"What is the square of {n}?", f"The square of {n} is {n * n}, because {n} x {n} = {n * n}."))
    for _ in range(25):
        total = rng.choice([100, 200, 400, 500, 1000])
        pct = rng.choice([5, 10, 20, 25, 50, 75])
        out.append(qa(f"What is {pct}% of {total}?", f"{pct}% of {total} is {total * pct // 100}."))
    return out


CODE_EXAMPLES = [
    ("Write a Python function to add two numbers.", "def add(a, b):\n    return a + b\n\nprint(add(3, 4))  # 7"),
    ("Write Python code to print numbers from 1 to 5.", "for i in range(1, 6):\n    print(i)"),
    ("How do I create a list in Python?", "fruits = ['apple', 'mango', 'banana']\nprint(fruits[0])  # apple"),
    ("Write a Python function to check if a number is even.", "def is_even(n):\n    return n % 2 == 0\n\nprint(is_even(10))  # True"),
    ("How do I take input in Python?", "name = input('What is your name? ')\nprint('Hello,', name)"),
    ("Write JavaScript code to print hello.", "console.log('Hello, world!');"),
    ("Write a JavaScript function to square a number.", "function square(n) {\n  return n * n;\n}\nconsole.log(square(5));  // 25"),
    ("How do I loop over an array in JavaScript?", "const fruits = ['apple', 'mango', 'banana'];\nfor (const f of fruits) {\n  console.log(f);\n}"),
    ("What does print do in Python?", "print shows text or values on the screen. print('Namaste') displays the word Namaste when the program runs."),
    ("Write Python code to find the largest of two numbers.", "a, b = 8, 12\nif a > b:\n    print(a, 'is larger')\nelse:\n    print(b, 'is larger')"),
    ("How do I make a dictionary in Python?", "student = {'name': 'Asha', 'age': 15}\nprint(student['name'])  # Asha"),
    ("Write a Python function to reverse a string.", "def reverse(s):\n    return s[::-1]\n\nprint(reverse('hello'))  # olleh"),
    ("How do I add two numbers in JavaScript?", "let a = 5;\nlet b = 7;\nconsole.log(a + b);  // 12"),
    ("What is a bug in programming?", "A bug is a mistake in code that makes the program behave wrongly. Debugging means finding and fixing those mistakes, often by reading errors carefully and testing small pieces."),
    ("How can I start learning to code?", "Start with Python basics: variables, if statements, loops and functions. Write one tiny program daily, use free exercises, and build small projects like a marks calculator or a guessing game."),
    ("Write Python code for a simple guessing game.", "import random\nsecret = random.randint(1, 10)\nguess = int(input('Guess 1 to 10: '))\nif guess == secret:\n    print('Correct!')\nelse:\n    print('Sorry, it was', secret)"),
]

GREETINGS = [
    ("Hello", "Hello! How can I help you today?"),
    ("Hi, who are you?", "Hi! I am Chintan, a tiny AI made by ChintanLM. I live fully in your browser and I am learning from text."),
    ("Namaste, kaise ho?", "Namaste! Main Chintan hoon, ek chhota AI. Main theek hoon, aap sunao, main aapki kya madad kar sakta hoon?"),
    ("Good morning", "Good morning! Have a great day. What would you like to learn or do today?"),
    ("Thank you", "You are welcome! Feel free to ask me another question."),
    ("Shukriya", "Aapka swagat hai! Kuch aur poochna hai?"),
    ("What can you do?", "I can answer simple questions, explain concepts, do small maths, share short code examples and write tiny poems or stories. I am tiny, so for deep research please check a big source too."),
    ("Are you ChatGPT?", "No, I am ChintanLM, a tiny language model of about 1.7 million parameters that runs entirely in a web browser. ChatGPT is a much larger cloud model. My strength is that I am private, offline and trainable on your own text."),
    ("Do you work offline?", "Yes. Once this page loads, everything runs on your own device. Your text never leaves your phone or computer."),
    ("Can you speak Hindi?", "I can chat in simple Roman Hindi, like: Namaste, khana khaya? Main thoda Hindi samajhta hoon. For full Devanagari I need training on Hindi text."),
    ("Tell me a joke.", "Why did the bicycle fall over? Because it was two tired!"),
    ("Tell me another joke.", "What do you call a fish wearing a bow tie? Sofishticated!"),
    ("I am bored. What should I do?", "Try learning a tiny skill: draw a bird, solve five maths sums, write four lines of a poem, or go for a ten-minute walk and notice three new things."),
]

STUDY_ADVICE = [
    ("How do I prepare for board exams?", "Make a timetable covering all subjects weekly. Revise each chapter after learning it, solve previous year papers, sleep seven to eight hours, and keep one day per week only for revision and weak topics."),
    ("How do I improve my maths?", "Practice a little daily instead of only before exams. Understand each step, redo questions you got wrong the next day, and learn multiplication tables up to twenty for speed."),
    ("How do I write a good paragraph?", "Begin with one clear main sentence. Add supporting sentences with examples and reasons. End with a sentence that wraps up the idea. Read it aloud once to catch rough spots."),
    ("How can I learn new words daily?", "Keep a small notebook. Learn five words with their meanings and one sentence each. Use two of them in speaking the same day. Review the notebook every Sunday."),
    ("What should I do if I forget in an exam?", "Stay calm, skip the question and attempt easier ones first. Often the answer returns later. Write related points you do know; memory works better when the mind is relaxed."),
    ("How do I stay focused while studying?", "Keep the phone in another room, study in twenty-five minute blocks with five-minute breaks, work at a clean desk, and tell yourself only this one topic for this block."),
    ("Give me tips for a school interview.", "Arrive on time, dress neatly, greet politely, answer honestly and listen fully before speaking. Asking a thoughtful question at the end leaves a good impression."),
    ("How do I take good notes?", "Write the main idea in your own words, not every sentence of the book. Use headings, short lines and arrows. Leave space on the right side to add questions later."),
    ("How can students save money?", "Track small daily spends in a notebook, avoid buying things just because friends have them, and save a fixed part of pocket money first. Small savings grow surprisingly fast."),
    ("What is a good morning routine?", "Wake at a fixed time, drink water, stretch or walk, take a bath, eat breakfast and plan your three most important tasks. A calm morning makes the whole day smoother."),
]

# --- v2 additions: everyday India + general knowledge (original text) ---
MORE_QA = [
    ("What is the largest state of India by area?", "Rajasthan is the largest Indian state by area, about 342,000 square kilometers. Madhya Pradesh is second and Maharashtra third."),
    ("Which is the most populous state in India?", "Uttar Pradesh is the most populous state in India, with more than 200 million people. It is followed by Maharashtra and Bihar."),
    ("What is the national bird of India?", "The Indian peacock is the national bird of India, chosen in 1963. The male has shining blue neck feathers and a long tail with eye-like spots."),
    ("What is the national animal of India?", "The Bengal tiger is the national animal of India. Project Tiger, started in 1973, protects tigers in reserves across the country."),
    ("When did India become independent?", "India became independent on 15 August 1947. Jawaharlal Nehru, its first prime minister, called it a tryst with destiny at midnight of that day."),
    ("What is the Indian Constitution?", "The Indian Constitution is the supreme law of India. Adopted on 26 November 1949 and in force from 26 January 1950, it lays down citizens' rights, duties and the structure of government."),
    ("What are fundamental rights?", "Fundamental rights are basic freedoms guaranteed by the Constitution, like equality before law, freedom of speech, and the right to constitutional remedies if rights are violated."),
    ("What is the UPSC?", "The UPSC is India's Union Public Service Commission. It conducts the Civil Services Examination for IAS, IPS and other top government posts, famous for being one of the toughest exams in the country."),
    ("How can I prepare for SSC or railway exams?", "Learn the syllabus, cover maths, reasoning, English and general awareness daily, practice previous papers with a timer, and revise short current-affairs notes every week."),
    ("What is a government scheme?", "A government scheme is a programme started by central or state government for public welfare, like scholarships, housing, health cover or farm support. Citizens apply through official portals or camps."),
    ("What should I do if my Aadhaar details are wrong?", "Visit an Aadhaar Permanent Enrolment Centre with supporting documents, or use the uidai.gov.in website for eligible online updates. Carry your current Aadhaar and correct documents like a birth certificate or passport."),
    ("What is Digital India?", "Digital India is a government programme to make services available online, expand internet access, and promote digital payments and skills, so citizens can use services from a phone instead of standing in queues."),
    ("How do I stay safe online?", "Use strong unique passwords, enable two-step verification, never share OTPs, and be careful with links that promise prizes. Official banks and government sites never ask for passwords on chat."),
    ("What is UPI?", "UPI, Unified Payments Interface, lets you pay instantly from your bank account using a phone app like BHIM, PhonePe or Google Pay. You only need a UPI ID or QR code, and payments work all day, even on holidays."),
    ("What is GST?", "GST, Goods and Services Tax, is a single national tax on goods and services that replaced many state taxes in 2017. Businesses collect it and pass it to the government using the GSTN portal."),
    ("What is a bank account?", "A bank account is where a bank keeps your money safely and records deposits and withdrawals. A savings account also pays small interest, and zero-balance Jan Dhan accounts help first-time savers."),
    ("What is interest?", "Interest is the price of borrowing money, or the reward for saving it. If a bank pays 4 percent interest on savings, Rs 1,000 becomes about Rs 1,040 in a year."),
    ("How can a small shopkeeper keep accounts?", "Write daily sales and expenses in a register or app, keep bills safely, separate home and shop money, and check cash against records every night. Clean accounts make loans and tax filing much easier."),
    ("Why is a balanced diet important for students?", "The brain needs glucose, protein, iron and sleep to concentrate. Students who skip breakfast or live only on fried snacks feel tired and forget faster in class."),
    ("What are symptoms of dehydration?", "Thirst, dry mouth, dark yellow urine, headache and tiredness are signs of dehydration. Drink water regularly, more so in Rajasthani summer heat, and use ORS if diarrhoea causes big fluid loss."),
    ("How can I improve my sleep?", "Fix the same wake time daily, avoid screens an hour before bed, keep the room dark and cool, and avoid tea or coffee late in the evening."),
    ("What is first aid?", "First aid is the immediate help given to an injured or sick person before a doctor arrives: stop bleeding with pressure, cool a burn with clean water, and call for emergency help quickly."),
    ("What number do I dial in an emergency in India?", "Dial 112 for the national emergency number in India, which connects police, fire and ambulance help. For police it is 100, fire 101 and ambulance 108 in many states."),
    ("How do trains help ordinary people in India?", "Trains are the cheapest long-distance travel for millions. They carry students, workers, farmers' produce and pilgrims between every corner of India, and sleeper class keeps long journeys affordable."),
    ("What should I carry on a long train journey?", "Carry your ticket and ID, water bottle, snacks, medicines, a lock for your bag, phone charger, and a small bag for valuables that stays with you during sleep."),
    ("What is the monsoon?", "The monsoon is the seasonal wind system that brings most of India's rain from June to September, when wind from the Indian Ocean blows inland and clouds release heavy rain, especially on the Western Ghats."),
    ("Why does Rajasthan get little rain?", "Rajasthan lies far from the sea and the Aravalli hills run parallel to the monsoon winds, so clouds pass without being forced up to rain. The Thar desert therefore stays dry."),
    ("What trees grow well in dry areas?", "Khejri, neem, babul and ber trees survive with little water and are common around villages in Rajasthan. Planting them stops soil from blowing away."),
    ("What is soil erosion?", "Soil erosion is the washing or blowing away of fertile top soil by rain and wind. Planting trees, keeping grass cover and making small check dams reduce erosion."),
    ("How does a farmer decide when to sow?", "Farmers watch the first monsoon rain, soil moisture and the local sowing calendar for crops like bajra, groundnut and cotton. Sowing too early in weak rain can waste seed."),
    ("What is a crop rotation?", "Crop rotation means growing different crops in the same field in different seasons. Rotating cereals with pulses like moong and tur keeps soil fertile and breaks pest cycles."),
    ("What is renewable diesel or CNG?", "CNG is compressed natural gas used as a cleaner fuel in vehicles, especially buses and autorickshaws. It burns cleaner than petrol or diesel but needs special cylinders and fuelling stations."),
    ("How do solar panels make electricity?", "Solar panels contain silicon cells that turn sunlight directly into electric current. Rooftop panels in sunny Rajasthan can power homes and save bills, though batteries store power for night use."),
    ("What is an electric vehicle?", "An electric vehicle runs on a battery-powered motor instead of petrol or diesel. It is quieter and cheaper to run per kilometer, but needs charging points and time to recharge."),
    ("What is a smart phone?", "A smartphone is a mobile phone with a touchscreen, internet and apps for messaging, maps, payments and learning. Even a basic smartphone can run this tiny AI model in a browser."),
    ("How do I take a good photo with a phone?", "Clean the lens, use daylight, tap the screen to focus on your subject, keep the horizon straight, and move closer instead of zooming far."),
    ("What is a password manager?", "A password manager is an app that safely stores strong unique passwords for all your accounts behind one master password, so you never reuse the same weak password everywhere."),
    ("How can I learn computer skills for a job?", "Learn typing, MS Word or LibreOffice, spreadsheets with formulas, email and online forms. Certificates aside, employers mainly check whether you can do real office tasks quickly."),
    ("What skills help in a job interview?", "Communication, punctuality, basic computer knowledge, teamwork and willingness to learn matter in almost every job. Prepare examples from school or home work that show these skills."),
    ("How do I write a job application?", "Write your name and contact details, the post you want, your education and skills in short lines, and a polite closing. Attach copies of certificates and keep originals ready for the interview."),
    ("What is a resume?", "A resume is a one or two page summary of your education, skills and experience for a job. Keep it honest, neatly spaced, and tailored to the post you are applying for."),
    ("What is freelancing?", "Freelancing means selling your skills, like typing, design or tuition, to clients directly instead of one fixed employer. Payments come per project, so finding clients and keeping trust matter most."),
    ("How can I speak confidently in public?", "Prepare three points, practise aloud, slow down, look at friendly faces, and accept small mistakes. Confidence grows from speaking often, not from waiting to feel perfect."),
    ("What is a debate?", "A debate is a formal discussion where two sides present arguments for and against a motion in front of listeners who judge. Good debaters listen carefully and answer the other side's points."),
    ("How do I write a letter to my friend?", "Start with place and date, greet your friend, write news in paragraphs, ask about them, and close with your name. Simple and warm letters are remembered longer than fancy ones."),
    ("What is the difference between weather and climate?", "Weather is the day-to-day condition of the sky, while climate is the average weather pattern of a place over many years. Rajasthan has a hot dry climate with occasional rainy weather."),
    ("Why do we see lightning before thunder?", "Light travels about a million times faster than sound. Both start together in the cloud, but the flash reaches your eyes instantly while thunder takes seconds to arrive."),
    ("What is an earthquake safety drill?", "During shaking, drop, cover and hold: crouch under a sturdy table, protect your head, and stay away from windows until shaking stops. Never use lifts during an earthquake."),
    ("What is a flood?", "A flood is overflow of water onto land that is normally dry, from heavy rain, rivers or dam release. Move to high ground, switch off electricity, and follow local warnings."),
    ("How can students help during a flood?", "Students can spread warnings, help elders shift to safe places, carry drinking water, and keep drains and school grounds clean so water flows out faster."),
]

STATE_CAPITALS = [
    ("Rajasthan", "Jaipur"), ("Uttar Pradesh", "Lucknow"), ("Madhya Pradesh", "Bhopal"),
    ("Maharashtra", "Mumbai"), ("Gujarat", "Gandhinagar"), ("Karnataka", "Bengaluru"),
    ("Kerala", "Thiruvananthapuram"), ("Tamil Nadu", "Chennai"), ("Punjab", "Chandigarh"),
    ("Haryana", "Chandigarh"), ("Bihar", "Patna"), ("West Bengal", "Kolkata"),
    ("Odisha", "Bhubaneswar"), ("Assam", "Dispur"), ("Jharkhand", "Ranchi"),
    ("Chhattisgarh", "Raipur"), ("Uttarakhand", "Dehradun"), ("Himachal Pradesh", "Shimla"),
    ("Goa", "Panaji"), ("Tripura", "Agartala"), ("Manipur", "Imphal"),
    ("Meghalaya", "Shillong"), ("Mizoram", "Aizawl"), ("Nagaland", "Kohima"),
    ("Arunachal Pradesh", "Itanagar"), ("Sikkim", "Gangtok"), ("Telangana", "Hyderabad"),
    ("Andhra Pradesh", "Amaravati"),
]

COUNTRY_CAPITALS = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("Australia", "Canberra"),
    ("Canada", "Ottawa"), ("Brazil", "Brasilia"), ("Egypt", "Cairo"),
    ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("China", "Beijing"), ("Russia", "Moscow"), ("England", "London"),
    ("Nepal", "Kathmandu"), ("Sri Lanka", "Sri Jayawardenepura Kotte"),
    ("Bangladesh", "Dhaka"), ("Pakistan", "Islamabad"), ("Bhutan", "Thimphu"),
    ("Maldives", "Male"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"), ("Singapore", "Singapore"),
    ("South Korea", "Seoul"), ("America", "Washington, D.C."),
]

# English -> Roman Hindi common sentences (fits the byte-BPE vocab well).
TRANSLATIONS = [
    ("How are you?", "Aap kaise hain?"),
    ("I am fine, thank you.", "Main theek hoon, dhanyawaad."),
    ("What is your name?", "Aapka naam kya hai?"),
    ("My name is Rahul.", "Mera naam Rahul hai."),
    ("Where are you from?", "Aap kahan se hain?"),
    ("I am from Rajasthan.", "Main Rajasthan se hoon."),
    ("Please give me water.", "Kripya mujhe paani dijiye."),
    ("How much does this cost?", "Iska kitna daam hai?"),
    ("I do not understand.", "Mujhe samajh nahi aaya."),
    ("Please speak slowly.", "Kripya dheere boliye."),
    ("Where is the school?", "School kahan hai?"),
    ("I want to learn English.", "Main English seekhna chahta hoon."),
    ("See you tomorrow.", "Kal milte hain."),
    ("Take care.", "Apna khayal rakhna."),
    ("Thank you very much.", "Aapka bahut bahut dhanyawaad."),
    ("Please help me.", "Kripya meri madad kijiye."),
]


def build_instruction_block(rng: random.Random) -> str:
    parts: list[str] = []
    for q, a in DEFINITIONS + CODE_EXAMPLES + GREETINGS + STUDY_ADVICE + MORE_QA:
        parts.append(qa(q, a))
    for state, capital in STATE_CAPITALS:
        parts.append(qa(f"What is the capital of {state}?", f"{capital} is the capital of {state}."))
    for country, capital in COUNTRY_CAPITALS:
        parts.append(qa(f"What is the capital of {country}?", f"{capital} is the capital of {country}."))
    for en, hi in TRANSLATIONS:
        parts.append(qa(f"Translate '{en}' in Roman Hindi.", hi))
    # Multi-turn conversations stay together as single parts (contiguous
    # exchanges) so the model learns follow-up behaviour.
    for convo in MULTITURN:
        parts.append("".join(qa(q, a) for q, a in convo))
    parts.extend(arithmetic_templates(rng))
    parts.extend(word_problem_templates(rng))
    rng.shuffle(parts)
    return "\n".join(parts)


# Multi-turn conversations: teaches the model to follow up on the PREVIOUS
# exchange instead of drifting to a random new topic (the #1 failure mode
# of tiny chat models). Exchanges inside one conversation are contiguous
# lines, exactly like the app builds its prompts.
MULTITURN = [
    [("What is gravity?", "Gravity is a force that pulls objects toward each other. Earth's gravity pulls things toward its center, which is why a ball you throw up comes back down."),
     ("Why does everything fall toward the center?", "Because gravity pulls every object toward Earth's center. The surface is always below us, so things fall downward from our point of view."),
     ("Give me one example.", "When you drop a mango from a tree, gravity pulls it straight down to the ground instead of floating sideways.")],
    [("What is photosynthesis?", "Photosynthesis is how green plants make food using sunlight, water and carbon dioxide, releasing oxygen."),
     ("What do plants need for it?", "Plants need sunlight, water from the soil through roots, and carbon dioxide from the air taken in through tiny openings in leaves."),
     ("And what do they release?", "They release oxygen, which animals and people breathe in.")],
    [("Hello", "Hello! How can I help you today?"),
     ("I want to learn Python.", "Great choice! Start with variables, then if statements, loops and functions. Write one tiny program daily."),
     ("What should my first program be?", "Try a marks calculator: take marks in three subjects with input, add them, and print the total and average.")],
    [("Give me tips to study better for exams.", "Make a weekly timetable, study in focused 25-minute blocks, test yourself instead of only re-reading, and revise after one day and one week."),
     ("I keep forgetting what I studied. What now?", "Use spaced practice: revise today, again tomorrow, then after a week. Testing yourself fixes memory far better than cramming."),
     ("How much sleep should I get?", "Students need about seven to eight hours. A tired brain forgets quickly, so sleep is part of studying, not a break from it.")],
    [("Namaste, kaise ho?", "Namaste! Main theek hoon, aap sunao."),
     ("Aaj main bahut thaka hua hoon.", "Thakan mein thoda aaram karo, paani piyo aur halka khaana khao. Kal subah fresh mind se padhai hogi."),
     ("Koi joke sunao.", "Cycle gir gayi kyunki woh two-tired thi!")],
    [("What is the capital of Rajasthan?", "Jaipur is the capital of Rajasthan."),
     ("Why is it called the Pink City?", "Jaipur's old buildings were painted pink in 1876 to welcome the Prince of Wales, and the colour stayed as the city's identity."),
     ("Which fort is most famous there?", "Amber Fort, built on a hill outside the city, is the most famous fort of Jaipur.")],
    [("How do I make masala chai?", "Boil water with crushed ginger, cardamom, cloves and tea leaves. Add milk and sugar, boil once more, strain and serve hot.") ,
     ("Can I make it without milk?", "Yes, make kadak chai only with water, tea leaves and spices. It will taste stronger and more bitter.")],
    [("Who are you?", "I am Chintan, a tiny Indian AI made by ChintanLM. I run fully in your browser."),
     ("Are you big like ChatGPT?", "No. ChatGPT is a giant cloud model. I have only 1.7 million parameters, so I know less, but I am private, offline and you can train me on your own text."),
     ("Can you speak Hindi?", "I can chat in simple Roman Hindi. For deeper Hindi I need training on Hindi text.")],
    [("Explain evaporation in simple words.", "Evaporation is water slowly turning into invisible vapour. Puddles shrink on a sunny day because their water evaporates into the air."),
     ("Why do wet clothes dry faster in sun?", "Sunlight warms the water in clothes, making it evaporate faster. Wind also carries the vapour away, so drying speeds up even more.")],
    [("I want to save money for a bicycle. How?", "Fix a weekly saving amount, keep it aside before spending, and track your progress in a notebook. Small savings add up quickly."),
     ("How long will it take?", "If the bicycle costs Rs 6,000 and you save Rs 200 every week, it will take about thirty weeks, roughly seven months.")],
    [("What is a noun?", "A noun names a person, place or thing, like teacher, Jaipur or book."),
     ("Give me an example sentence.", "The teacher in Jaipur gave a book to the student. Teacher, Jaipur, book and student are all nouns here."),
     ("Now what is a verb in it?", "Gave is the verb. It shows the action in the sentence.")],
    [("Hello, good morning!", "Good morning! How can I help you today?"),
     ("Tell me a short fact.", "Honey bees do a waggle dance to tell other bees where flowers are.")],
    [("What is UPI?", "UPI lets you pay instantly from a bank account using a phone app. You need only a UPI ID or a QR code."),
     ("Is it safe?", "It is safe if you never share your PIN or OTP with anyone. Only enter your PIN while paying, never while receiving money."),
     ("Can I pay a shopkeeper with it?", "Yes. Scan the shopkeeper's QR code, enter the amount, confirm, and only then type your UPI PIN.")],
    [("Why is the sky blue?", "Air molecules scatter blue sunlight more than other colours, so the sky looks blue."),
     ("Then why is sunset orange?", "At sunset sunlight travels through more air. The blue gets scattered away before reaching you, leaving mainly orange and red light.")],
    [("Teach me a new English word.", "Today's word is 'reluctant'. It means unwilling or hesitant. Example: I was reluctant to swim in cold water."),
     ("Use it in another sentence.", "Being a little nervous, she was reluctant to speak first in the debate.")],
    [("How many days are there in a leap year?", "A leap year has 366 days because February gets an extra day, 29 February."),
     ("Why does that extra day come?", "Earth takes about 365 and a quarter days to orbit the Sun. Adding one day every four years keeps the calendar in step with seasons.")],
    [("I am nervous about my first job interview. Help?", "Prepare a one-minute introduction, revise your certificates, dress neatly, and practise common questions aloud with a friend."),
     ("What if I do not know an answer?", "Say honestly that you do not know yet but are willing to learn. Interviewers respect honesty more than made-up answers.")],
    [("What did the thirsty crow do?", "The thirsty crow dropped stones one by one into the pitcher until the water rose high enough to drink from."),
     ("What is the moral of that story?", "The moral is to use your intelligence calmly. Where there is a will, and a clear plan, there is a way.")],
]


def word_problem_templates(rng: random.Random) -> list[str]:
    out = []
    items = [("pens", "pen", 5, 50), ("notebooks", "notebook", 40, 120), ("oranges", "orange", 3, 30),
             ("marbles", "marble", 2, 20), ("candies", "candy", 1, 10), ("apples", "apple", 8, 60)]
    for _ in range(70):
        plural, singular, lo, hi = rng.choice(items)
        n = rng.randint(2, 15)
        price = rng.randint(lo, hi)
        out.append(qa(f"A {singular} costs Rs {price}. How much do {n} {plural} cost?",
                      f"{n} {plural} at Rs {price} each cost {n} x {price} = Rs {n * price}."))
    for _ in range(50):
        total = rng.randint(20, 200)
        given = rng.randint(2, total - 1)
        out.append(qa(f"Rita had Rs {total}. She spent Rs {given}. How much money is left?",
                      f"Rs {total} minus Rs {given} equals Rs {total - given}, so Rs {total - given} is left."))
    for _ in range(40):
        a, b = rng.randint(12, 60), rng.randint(12, 60)
        out.append(qa(f"What is {a} + {b}? Show the steps.",
                      f"{a} + {b}: first add {a} + {b // 10 * 10}, which is {a + b // 10 * 10}, then add {b % 10} to get {a + b}. So {a} + {b} = {a + b}."))
    return out


FACT_PARAGRAPHS = """India is a country of great diversity.
Twenty-two languages are recognised in the eighth schedule of the Indian constitution, and hundreds of dialects are spoken across its states. Hindi is the most widely spoken language, while English is commonly used in education, business and government.
The monsoon winds bring most of India's rain between June and September. Farmers depend on this rain for crops like rice, cotton and millets, so a good monsoon means prosperity for villages.

Rajasthan is India's largest state by area.
Its capital is Jaipur, also called the Pink City because of the colour of many of its old buildings. The Thar desert covers much of western Rajasthan, but the Aravalli hills, rivers like the Chambal and the famous forts of Jodhpur, Udaipur and Jaisalmer make the state rich in history and nature.
Festivals like Teej, Gangaur and the Pushkar fair show the colours of Rajasthani culture: music, dance, turbans, jewellery and food like dal baati churma.

The human body is a remarkable machine.
The heart pumps about one hundred thousand times every day, sending blood through vessels that could stretch around Earth more than twice. The brain contains around eighty-six billion neurons connected by tiny junctions called synapses. Even when we sleep, the brain stays busy organising memories and pruning unneeded connections.
Doctors advise at least sixty minutes of active play daily for children, because movement builds strong bones, a healthy heart and a sharp mind.

Science grows by asking questions and testing answers.
A good experiment changes only one thing at a time, measures the result carefully and repeats the test. When many experiments agree, scientists form a theory, which is the strongest kind of explanation in science, not a mere guess.
Isaac Newton described gravity with mathematics, Marie Curie discovered two new elements while studying radioactivity, and Indian scientists like Jagadish Chandra Bose and C. V. Raman made discoveries that changed the world.

Computers store information as binary digits.
A bit is either zero or one, and billions of bits together can represent numbers, letters, pictures, songs and videos. Modern chips pack billions of transistors onto a piece of silicon smaller than a postage stamp, switching them on and off billions of times per second.
The web browser on your phone is a powerful computer program: it downloads pages, draws them on screen, runs JavaScript, and protects your privacy with encryption and sandboxing.
"""


PLAIN_TEXTS = [
    ("What are some fun facts about animals?", "The blue whale is the largest animal ever known, longer than three school buses. Octopuses have three hearts and blue blood. Honey bees dance to tell their sisters where flowers are."),
    ("Fun fact please.", "Honey bees do a waggle dance to tell other bees the direction and distance of flowers. It is one of the few languages animals use for reasons beyond the present moment."),
    ("Tell me about the sun.", "The sun is a star at the center of our solar system. It is so large that about 1.3 million Earths could fit inside it. Its energy comes from nuclear fusion in its core."),
    ("Tell me about the moon.", "The moon is Earth's only natural satellite. It circles Earth about every twenty-seven days and its gravity pulls the oceans, causing tides. Humans first landed on the moon in 1969."),
    ("What is a rainbow?", "A rainbow appears when sunlight passes through raindrops. Each drop bends and splits the light into colours, forming an arc. You can only see a rainbow when the sun is behind you and rain is in front."),
    ("Why do leaves change colour in autumn?", "Trees make less chlorophyll as days shorten, so the green fades and orange and red pigments show. In much of India this is less common because most trees stay green through winter."),
    ("What is a desert?", "A desert is a place that receives very little rain, less than about twenty-five centimetres a year. Deserts can be hot like the Thar or cold like Antarctica."),
    ("Describe a village morning.", "Before sunrise the village wakes to roosters and temple bells. Women draw water and sweep courtyards, children leave for school with bags on their backs, and farmers walk to the fields with tools on their shoulders."),
    ("Describe the sea at sunset.", "The sun drops toward the water and paints the sky gold and pink. Waves keep arriving softly, boats turn dark against the light, and the air smells of salt and rain."),
]


def build_corpus(download: bool = True, repeats: int = 8, *,
                 offline: bool = False, cache_dir: Path = CACHE_DIR) -> str:
    rng = random.Random(42)
    chunks: list[str] = [FACT_PARAGRAPHS.strip() + "\n"]
    for q, a in PLAIN_TEXTS:
        chunks.append(qa(q, a))

    if download or offline:
        for url, max_chars, title, expected_sha256 in BOOKS:
            try:
                text = fetch(url, title=title, expected_sha256=expected_sha256,
                             cache_dir=cache_dir, offline=offline)
                if max_chars:
                    text = text[:max_chars]
                chunks.append(f"\n{title}\n\n{text}\n")
                print(f"books: {title} ({len(text):,} chars)")
            except CorpusError:
                raise
            except Exception as e:  # network hiccup: keep going with built-in data
                print(f"warning: could not download {title}: {e}")

    for i in range(repeats):
        block = build_instruction_block(random.Random(1000 + i))
        chunks.append("\n" + block + "\n")
    return "\n".join(chunks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="rebuild from cached checksum-verified sources in data/sources/ (no network)")
    ap.add_argument("--check", action="store_true",
                    help="compare the rebuild with data/corpus.txt instead of writing it")
    ap.add_argument("--repeats", type=int, default=8, help="instruction block repeats")
    args = ap.parse_args()

    try:
        corpus = build_corpus(download=not args.offline, repeats=args.repeats, offline=args.offline)
    except CorpusError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    data = corpus.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()

    if args.check:
        current = OUT.read_bytes() if OUT.exists() else b""
        if data == current:
            print(f"OK: {OUT.relative_to(ROOT)} matches rebuild (sha256 {digest})")
            return
        print(
            f"error: rebuild does not match {OUT.relative_to(ROOT)}\n"
            f"  rebuilt  sha256 {digest} ({len(data):,} bytes)\n"
            f"  on disk  sha256 {hashlib.sha256(current).hexdigest()} ({len(current):,} bytes)",
            file=sys.stderr,
        )
        sys.exit(1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(f"wrote {OUT}  ({len(corpus):,} chars, {len(data):,} bytes)")
    print(f"corpus sha256: {digest}")
    if args.repeats == 8 and digest != CORPUS_SHA256:
        print(f"warning: corpus differs from the pinned starter corpus (sha256 {CORPUS_SHA256})",
              file=sys.stderr)


if __name__ == "__main__":
    main()
