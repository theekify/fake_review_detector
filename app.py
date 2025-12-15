import pickle
import gradio as gr
import re

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

# Clean function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

# Predict function
def predict(review):
    cleaned = clean_text(review)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    
    # Map CG/OR to Fake/Real
    if prediction == "OR":
        return "Real Review"
    else:
        return "Fake Review"

# Create interface
interface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(placeholder="Enter a product review...", lines=4),
    outputs="text",
    title="Fake Review Detector",
    description="Detect if a product review is fake or real.",
    
)

# Launch
if __name__ == "__main__":
    interface.launch()