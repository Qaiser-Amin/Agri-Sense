# Agri Sense AI — Streamlit MVP

A structured Streamlit app for plant disease detection using your EfficientNetB0 Keras model.

## Project structure

- `app.py` — main Streamlit app
- `model/` — saved `.keras` model and class labels
- `utils/` — preprocessing, prediction, labels, styles, history, recommendations
- `llm/` — OpenAI-powered assistant logic
- `assets/` — future CSS and icons

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Environment variables

```bash
export OPENAI_API_KEY="your_key_here"
export OPENAI_MODEL="gpt-5.4"
export AGRI_MODEL_PATH="model/plant_disease_best.keras"
export AGRI_CLASS_NAMES_PATH="model/class_names.json"
```

## Important

Place your trained model file in:

```bash
model/plant_disease_best.keras
```

Or point `AGRI_MODEL_PATH` to the correct location.
