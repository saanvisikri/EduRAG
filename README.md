# EduRAG

## Why I made this

I use ChatGPT/Claude a lot to study for exams, and it genuinely helps. The problem is that the wording it gives me is never the wording my teacher or textbook uses. In theory subjects you lose marks if you don't use the textbook's language, even if your answer is right. And if the answer is hiding somewhere in a 200-page book, I really don't want to flip through all of it just to find one paragraph. So I built this. You drop in your own textbook (PDF, Word or TXT), ask a question in normal English, and it answers from your book. It also tells you the file and page it got the answer from, so you can go and check it yourself. Please note:
It's not trying to replace ChatGPT/Claude rather, I use it to find the exact textbook wording fast, and then I go to an AI if I want a bigger explanation which is possible by adding my direct API keys in the website itself.

## What it can do

- Upload as many books as you want. If you have your textbook and your own typed-up notes, put both in and it searches them together.
- Gives a short answer with the file, page and chapter it came from.
- If your book doesn't actually cover the question, it looks it up on Wikipedia and labels the answer "Not from your textbook". That way you always know what came from your book and what didn't.
- Makes summaries, revision notes and flashcards for any book.(the flashcard feature needs an API key which you can fetch for free from certain providers ive used gemini and grok)
- Works without any API key. It just pulls the best sentences from your book. If you add a free Gemini or Groq key, it writes proper answers instead.
- There's a "load the sample textbooks" button if you just want to try it quickly, thats my demo version

I tested it with my own study material that was provided by my professors, PDFs and Word files, asked questions about the text, and it worked well for me.

## How to run it

```
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Then go to http://localhost:8000.

The first time you run it, it downloads a ~90 MB embedding model, so you need internet for that. After that, search works offline.

If you want AI answers, you can add a free key. Get a Gemini key from aistudio.google.com/apikey (starts with `AIza`) or a Groq key from console.groq.com/keys (starts with `gsk_`). Paste it in the sidebar and press "Test & save key". If the key doesn't work, the app tells you exactly why.

## Files

| File | What it does |
|---|---|
| `rag.py` | loads the files, chunks them, embeds them, searches, and makes the offline answer |
| `llm.py` | talks to Gemini/Groq, figures out which models your key can use, and switches if one fails |
| `web.py` | the Wikipedia fallback |
| `app.py` | the FastAPI server and routes |
| `static/` | the web page (plain HTML/CSS/JS) |

## How it works

1. **Chunking.** The text is split into sentences and grouped into passages of about 110 words. One sentence overlaps between passages so ideas don't get cut in half. Every passage remembers its file, page and chapter heading, and that's where the citations come from.
2. **Embeddings.** Each passage is turned into a 384-number vector with `all-MiniLM-L6-v2`, which runs locally through `fastembed`/ONNX. Passages with similar meaning get similar vectors, so "ML" can match "machine learning".
3. **Hybrid search.** I run two searches and merge them. One is semantic (cosine similarity on the embeddings) and the other is BM25 keyword search. They're combined with Reciprocal Rank Fusion, where the score is the sum of 1/(60+rank). Semantic search catches reworded questions and BM25 catches exact terms, so they cover for each other.
4. **Answering.** The top passages go to the AI with the instruction to answer only from them, cite them as `[n]`, or say `NOT_IN_TEXTBOOK`. With no key, the app picks the best-matching sentences itself, also using embeddings.
5. **Out-of-book check.** If the best cosine similarity is below 0.30, or the AI says `NOT_IN_TEXTBOOK`, the app decides your book doesn't cover it and goes to Wikipedia with a clear label.
6. **Not breaking.** It checks which models your key can use and switches between models, and between Gemini and Groq, if one fails. If the AI is completely down, you still get an answer instead of a crash.
7. **Study tools.** Summary, notes and flashcards work on any book. For long books it picks the most important passages using embeddings instead of reading the whole thing.

## Why embeddings this time

My first version used TF-IDF, which only matches exact words. If I asked "What is a CNN used for?" and the book only said "CNNs are...", the answer felt vague because of that tiny mismatch. Switching to embeddings plus BM25 was the first thing I wanted to fix, and this version does that.

## What it can't do yet

- Scanned PDFs have no text layer, so they would need OCR, which I haven't added. Tables and equations also come out badly.
- I picked the 0.30 threshold by hand from a few examples. To set it properly I'd need a bigger set of questions with the right answers marked.
- The Wikipedia fallback is fine for general topics but not great for very specialised ones specially complex tech questions
- It's a local app for one person. Everyone shares the same library which can cause security concerns and its not expandable yet.

## If I keep working on it

- Cross-encoder reranking so the top results are better
- OCR or OXR for scanned books
- A separate library for each user
- A proper test set to measure retrieval (recall@k), instead of just trusting my own testing I want to use a proper analysation matrix
- Test with a larger dataset and more complex questions
