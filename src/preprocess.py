import torch
import os
import zipfile
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class Preprocess(object):
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.device = None

    def load(self, local_file):
        if not local_file:
            raise ValueError("ClearML Serving получил пустой путь к модели (None).")
        if os.path.isfile(local_file) and local_file.endswith('.zip'):
            extract_dir = os.path.join(os.path.dirname(local_file), "unpacked_model")

            if not os.path.exists(extract_dir):
                with zipfile.ZipFile(local_file, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)

            inner_contents = os.listdir(extract_dir)
            if len(inner_contents) == 1 and os.path.isdir(os.path.join(extract_dir, inner_contents[0])):
                model_path = os.path.join(extract_dir, inner_contents[0])
            else:
                model_path = extract_dir
        else:
            model_path = local_file

        self.tokenizer = AutoTokenizer.from_pretrained("ai-forever/ruRoberta-large")
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()

        return self.model

    def process(self, body, *args, **kwargs):
        text = ""
        if isinstance(body, dict):
            text = body.get("text", "")
            if not text and "data" in body and isinstance(body["data"], dict):
                text = body["data"].get("text", "")
        elif isinstance(body, str):
            text = body

        if not text or not str(text).strip():
            return {"error": "Empty text received"}

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            model_output = self.model(**inputs)
            probs = torch.nn.functional.softmax(model_output.logits, dim=-1)

        data = probs.cpu().tolist()[0]

        class_mapping = {0: "NEUTRAL", 1: "POSITIVE", 2: "NEGATIVE"}
        pred_class_id = data.index(max(data))

        return {
            "sentiment": class_mapping.get(pred_class_id, "Unknown"),
            "confidence": float(data[pred_class_id]),
            "probabilities": {class_mapping[i]: float(prob) for i, prob in enumerate(data)},
        }
