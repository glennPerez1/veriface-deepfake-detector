# VeriFace Demo Script (2 Minutes)

Author: **Gagandeep Singh** · Mentor: **Priyanshi Patel**

Say **"the model scores this as likely manipulated"** — never **"this is fake"**. Open the deployed link a few minutes early to wake the app.

## 0:00 – 0:20 · Home
- Point to the top navigation (`Home`, `Analyze`, `Model report`, `How it works`, `About`), headline, and **example verdict scale** (`Below 5%`, `5 to 90%`, `Above 90%`).
- Say: *"VeriFace screens face photos and short videos using our fine-tuned model on the full frame. Instead of forcing yes or no, ambiguous scores land in Inconclusive."*

## 0:20 – 0:55 · Analyze
- Click **Analyze a file**, drop a face photo (or short clip <= 30 s).
- Show **Advanced settings** (video frames slider), lazy model loading message, the **horizontal verdict scale**, face preview (or video score timeline + top 5 frames), and **Download JSON report**.
- Mention: *"Uploads stay temporary and are deleted after analysis; JSON reports omit raw pixels."*

## 0:55 – 1:30 · Model report
- Highlight **key numbers** (`n=108`: AUC `0.8318` → `0.9678`, face swaps `0.7483` → `0.9712`), **confusion matrices**, and the **repeated-evaluation disclosure**.
- Call out limitations honestly:
  - *"All 5 smartphone face swaps in our independent video check landed in Inconclusive."*
  - *"In a manual test, a real photo edited with Gemini (background, lighting, hairstyle) scored 0.4% and was missed."*
- Briefly note failure cases and before/after history sit collapsed right underneath.

## 1:30 – 2:00 · How it works & About
- Skim the 6-stage pipeline and three-tier verdict scale, then **About** (Mentor: Priyanshi Patel, GitHub repo, licences).
- Close: *"VeriFace fine-tuned lives in a private Hugging Face repo loaded via Streamlit Secrets, strictly for non-commercial research and portfolio screening — always a screening signal, not proof."*
