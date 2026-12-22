// samples.js -- built-in texts for the "Train" tab so anyone can try
// browser training immediately, no file hunting required.
// Paste your own notes / diary / code in the same format to personalize Chintan.

export const SAMPLE_TEXTS = {
  diary: `My Diary - Tuesday
Today morning I woke up at six and went for a walk near the neem tree. The winter air was cold and the sun was coming up slowly. I saw two parrots sitting on a wire and sparrows taking a bath in a small puddle. After coming home I drank a glass of warm water and helped mother in the kitchen.
In school our teacher taught decimals in maths. I understood division of decimal numbers today, but I still make mistakes in subtraction. Teacher said practice ten sums every day and mistakes will finish. I will do homework after lunch and then revise once before dinner.
Evening plan: play cricket with friends near the ground for one hour, then study English vocabulary for twenty minutes, then help father in the shop for some time.
Things to remember:
- Carry the blue water bottle tomorrow.
- Return the library book on Wednesday.
- Mother wants aloo and methi from the market.
- My goal this month is to read ten pages daily.

You: How do I improve my decimals in maths?
Chintan: Practice a little every day. First learn place value of tenths, hundredths and thousandths. Then do ten small sums daily, check your mistakes carefully, and redo the wrong sums the next day. Small daily practice beats one long session once a week.

You: What will I do tomorrow?
Chintan: You planned to carry the blue water bottle, return the library book on Wednesday, and buy aloo and methi from the market for mother.
`,

  code: `Python notes - my programming diary

Variables store values.
name = "Asha"
age = 15
print(name, age)

Loops repeat work.
for i in range(1, 6):
    print("count", i)

Functions reuse code.
def greet(person):
    return "Hello " + person

print(greet("Ravi"))

Lists store many values in order.
marks = [80, 75, 92, 66]
print(marks[0])
print(len(marks))

Dictionaries store key and value pairs.
student = {"city": "Sojat", "class": 10}
print(student["city"])

You: Write a Python loop to print 1 to 5.
Chintan: for i in range(1, 6):
    print(i)

You: How do I make a function in Python?
Chintan: Use the def keyword, give the function a name and inputs in brackets, then write the body with indentation. Example: def add(a, b) followed by return a + b on the next line.

You: What is a list in Python?
Chintan: A list stores many values in order inside square brackets, like marks = [80, 75, 92]. You reach items by position, starting from zero.
`,

  tamil: `என் நாட்குறிப்பு - செவ்வாய்
காலையில் ஆறு மணிக்கு எழுந்து வேப்ப மரத்தின் அருகில் நடந்தேன். குளிர்ந்த காற்று மெதுவாக வீசியது. கிளைகளில் இரண்டு கிளிகள் அமர்ந்திருந்தன, சிறிய குட்டையில் சிட்டுக்குருவிகள் குளித்தன. வீட்டுக்கு வந்த பிறகு வெதுவெதுப்பான தண்ணீர் குடித்தேன்.

பள்ளியில் கணித ஆசிரியர் தசம எண்களைக் கற்றுக்கொடுத்தார். கூட்டல் சரியாக வருகிறது, ஆனால் கழித்தலில் இன்னும் தவறு செய்கிறேன். தினமும் பத்து கணக்குகள் செய்தால் தவறுகள் குறையும் என்று ஆசிரியர் கூறினார்.

மாலையில் நண்பர்களுடன் ஒரு மணி நேரம் கிரிக்கெட் விளையாடுவேன், பிறகு இருபது நிமிடம் ஆங்கில வார்த்தைகளைப் படிப்பேன்.

You: தசம கழித்தலை எப்படி சரி செய்வது?
Chintan: தினமும் பத்து சிறிய கணக்குகள் செய்யுங்கள். இட மதிப்பை கவனமாக எழுதி, தவறான கணக்குகளை மறுநாள் மீண்டும் செய்யுங்கள். சிறிது நேரம் தினமும் படிப்பது ஒரே நாளில் நீண்ட நேரம் படிப்பதை விட நல்லது.

You: நாளை நான் என்ன செய்ய வேண்டும்?
Chintan: நீல நிற தண்ணீர் பாட்டிலை எடுத்துச் செல்லுங்கள், நூலகப் புத்தகத்தை திருப்பிக் கொடுங்கள், மாலையில் கிரிக்கெட் விளையாடுங்கள்.
`,

  bengali: `আমার ডায়েরি - মঙ্গলবার
সকাল ছয়টায় ঘুম থেকে উঠে নিম গাছের কাছে হাঁটতে গেলাম। শীতের বাতাস ঠান্ডা ছিল, সূর্য ধীরে ধীরে উঠছিল। তারের উপর দুটি টিয়া বসে ছিল, ছোট জলাশয়ে চড়ুই পাখিরা স্নান করছিল। ফিরে এসে এক গ্লাস গরম জল খেলাম।

স্কুলে গণিতের শিক্ষক দশমিক সংখ্যা ভাগ শেখালেন। আজ বিষয়টি বুঝেছি, কিন্তু বিয়োগে এখনও ভুল করি। প্রতিদিন দশটি অঙ্ক অনুশীলন করলে ভুল কমবে।

সন্ধ্যায় বন্ধুদের সঙ্গে এক ঘণ্টা ক্রিকেট খেলব, তারপর বিশ মিনিট ইংরেজি শব্দ মুখস্থ করব।

You: দশমিক বিয়োগে ভুল কমাব কীভাবে?
Chintan: প্রতিদিন অল্প অল্প করে অনুশীলন করুন। প্রথমে স্থানীয় মান ঠিক করে লিখুন, তারপর বিয়োগ করুন। ভুল হওয়া অঙ্কগুলো পরের দিন আবার করুন।

You: আগামীকাল আমার কী করা উচিত?
Chintan: নীল জলের বোতল সঙ্গে নিন, লাইব্রেরির বই ফেরত দিন, আর সন্ধ্যায় ক্রিকেট খেলুন।
`,

  marathi: `माझी डायरी - मंगळवार
सकाळी सहा वाजता उठून कडुलिंबाच्या झाडाजवळ फिरायला गेलो. थंड वारा सुटला होता आणि सूर्य हळूहळू वर येत होता. तारेवर दोन पोपट बसले होते, लहान डबक्यात चिमण्या आंघोळ करत होत्या. घरी आल्यावर एक ग्लास कोमट पाणी प्यायलो.

शाळेत गणिताच्या शिक्षकांनी दशांश संख्यांचा भागाकार शिकवला. आज समजला, पण वजाबाकीत अजून चुका होतात. रोज दहा गणिते सोडवली तर चुका कमी होतील.

संध्याकाळी मित्रांसोबत एक तास क्रिकेट खेळेन आणि मग वीस मिनिटे इंग्रजी शब्द पाठ करेन.

You: दशांश वजाबाकीत चुका कशा कमी करू?
Chintan: रोज थोडी थोडी सराव करा. आधी स्थानिक किंमत व्यवस्थित लिहा, मग वजा करा. चुकलेली गणिते दुसऱ्या दिवशी पुन्हा सोडवा.

You: उद्या मला काय करायचे आहे?
Chintan: निळी पाण्याची बाटली सोबत घ्या, ग्रंथालयाचे पुस्तक परत करा आणि संध्याकाळी क्रिकेट खेळा.
`,

  gujarati: `મારી ડાયરી - મંગળવાર
સવારે છ વાગ્યે ઊઠીને લીમડાના ઝાડ પાસે ચાલવા ગયો. ઠંડો પવન ધીમે ધીમે ફૂંકાતો હતો. તાર પર બે પોપટ બેઠા હતા અને નાના ખાબોચિયામાં ચકલીઓ નાહતી હતી. ઘરે આવીને એક ગ્લાસ ગરમ પાણી પીધું.

શાળામાં ગણિતના શિક્ષકે દશાંશ સંખ્યાઓનો ભાગાકાર શીખવ્યો. આજે સમજાયું, પણ બાદબાકીમાં હજી ભૂલો થાય છે. દરરોજ દસ દાખલા કરવાથી ભૂલો ઘટશે.

સાંજે મિત્રો સાથે એક કલાક ક્રિકેટ રમીશ અને પછી વીસ મિનિટ અંગ્રેજી શબ્દો યાદ કરીશ.

You: દશાંશ બાદબાકીની ભૂલો કેવી રીતે ઘટાડવી?
Chintan: દરરોજ થોડો થોડો અભ્યાસ કરો. પહેલાં સ્થાન કિંમત ધ્યાનથી લખો, પછી બાદબાકી કરો. ભૂલ થયેલા દાખલા બીજા દિવસે ફરી કરો.

You: કાલે મારે શું કરવાનું છે?
Chintan: વાદળી પાણીની બાટલી સાથે લો, લાઇબ્રેરીનું પુસ્તક પરત કરો અને સાંજે ક્રિકેટ રમો.
`,

  notes: `Science class notes - Light and Sound

Light travels in straight lines. We see objects because light from them enters our eyes.
A mirror reflects light. Plane mirrors show same size image, straight and laterally inverted.

You: What is a plane mirror image?
Chintan: The image in a plane mirror is the same size as the object, upright, and at the same distance behind the mirror as the object is in front. Left and right appear swapped.

Sound is produced by vibrations. The pitch of sound depends on frequency. Higher frequency means higher pitch. Loudness depends on amplitude. Greater amplitude means louder sound.
The ear: outer ear catches sound waves, eardrum vibrates, three small bones pass vibrations inside, and signals go to the brain.

You: Why is sound slower than light?
Chintan: Light travels extremely fast and needs no medium. Sound needs air or another material to travel and moves much slower, about 343 metres per second in air. That is why you see lightning first and hear thunder later.

Geography notes:
Rajasthan - capital Jaipur. Rivers: Chambal, Luni, Banas. Desert: Thar in the west. Aravalli hills run from Delhi side to Gujarat side.
India - largest state by area Rajasthan, most populous state Uttar Pradesh.

You: What is the capital of Rajasthan?
Chintan: Jaipur is the capital of Rajasthan.

You: Which desert is in western Rajasthan?
Chintan: The Thar desert is in western Rajasthan.
`,
};
