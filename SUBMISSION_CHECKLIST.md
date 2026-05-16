# Submission Checklist

**Name:** Ayush Gupta  
**Student ID:** 033993074

1. Unzip the project package.
2. Open the report PDF: `docs/LexiSearch_Report.pdf`.
3. Open the presentation: `docs/LexiSearch_Presentation.pptx` or `docs/LexiSearch_Presentation.pdf`.
4. Run the code checks:

```bash
python scripts/build_index.py
python scripts/evaluate.py
python -m unittest discover -s tests
```

5. Upload the implementation to GitHub Classroom:

```bash
git init
git add .
git commit -m "Final project: LexiSearch"
git branch -M main
git remote add origin <your GitHub Classroom repo URL>
git push -u origin main
```

6. Optional bonus: deploy `app.py` using Streamlit Community Cloud, Render, Railway, or another host, then submit the live URL.
