python -m venv venv
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# install dep
pip install -r requirements.txt

# run
uvicorn main:app --reload

