import os
import numpy as np
import seaborn as sns

from clearml import Task, Dataset, OutputModel
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset as HFDataset

os.environ["CLEARML_LOG_MODEL"] = "False"

task = Task.init(
    project_name="TextClassification",
    task_name="ruRoBERTa_finetune",
    output_uri=True
)

task.set_parameter("Env/PIP_EXTRA_INDEX_URL", "https://download.pytorch.org/whl/cu130")

task.set_packages(packages=[
    "torch",
    "numpy",
    "pandas",
    "transformers",
    "datasets",
    "scikit-learn",
    "seaborn",
    "matplotlib",
    "clearml",
    "accelerate",
    "python-dotenv",
])

hyperparams = {
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 16,
    "gradient_accumulation_steps": 2,
    "per_device_eval_batch_size": 32,
    "model_uri": "ai-forever/ruRoberta-large",
    "model_name": "ruRoBERTa-ruSentiment-model-finetuned",
    "epochs": 2,
    "max_seq_length": 128,
    "clearml_dataset_id": "82d79d3fb67446ad84ee9a063fbf4ce3",
    "save_strategy": "epoch",
    "eval_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "f1",
    "logging_steps": 10,
    "padding": "max_length",
    "truncation": True,
    "output_dir": "./results",
    "use_fp16": True,
    "save_total_limit": 1,
    "model_save_path": "./best_model",
    "model_version": "1.0.0",
    "model_tags": ["transformers", "torch"],
}

hyperparams = task.connect(hyperparams)
task.execute_remotely(queue_name="TextClassification", clone=False)

dataset_path = Dataset.get(dataset_id=hyperparams["clearml_dataset_id"]).get_local_copy()

tokenizer = AutoTokenizer.from_pretrained(hyperparams["model_uri"])
model = AutoModelForSequenceClassification.from_pretrained(hyperparams["model_uri"], num_labels=3)

train_dataset, val_dataset = HFDataset.from_csv(os.path.join(dataset_path, "train.csv")), HFDataset.from_csv(
    os.path.join(dataset_path, "test.csv"))
train_dataset = train_dataset.rename_column("sentiment", "label")
val_dataset = val_dataset.rename_column("sentiment", "label")


def tokenize_function(examples):
    return tokenizer(examples["text"], padding=hyperparams["padding"], truncation=hyperparams["truncation"], max_length=hyperparams["max_seq_length"])


train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)


class MetricsCallback:
    def __init__(self):
        self.final_labels = []
        self.final_preds = []

    def __call__(self, pred):
        logits, labels = pred
        predictions = np.argmax(logits, axis=-1)
        self.final_labels = labels
        self.final_preds = predictions
        return {'accuracy': accuracy_score(labels, predictions), 'f1': f1_score(labels, predictions, average="macro")}


metrics_handler = MetricsCallback()

training_args = TrainingArguments(
    output_dir=hyperparams["output_dir"],
    learning_rate=hyperparams["learning_rate"],

    per_device_train_batch_size=hyperparams["per_device_train_batch_size"],
    gradient_accumulation_steps=hyperparams["gradient_accumulation_steps"],
    per_device_eval_batch_size=hyperparams["per_device_eval_batch_size"],

    fp16=hyperparams["use_fp16"],
    num_train_epochs=hyperparams["epochs"],

    logging_steps=hyperparams["logging_steps"],
    report_to="clearml",
    save_strategy=hyperparams["save_strategy"],
    eval_strategy=hyperparams["eval_strategy"],
    save_total_limit=hyperparams["save_total_limit"],
)

training_args.eval_strategy = hyperparams["eval_strategy"]
training_args.save_strategy = hyperparams["save_strategy"]
training_args.load_best_model_at_end = hyperparams["load_best_model_at_end"]
training_args.metric_for_best_model = hyperparams["metric_for_best_model"]

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=metrics_handler,
)

trainer.train()

cm = confusion_matrix(y_true=metrics_handler.final_labels, y_pred=metrics_handler.final_preds)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
plt.ylabel('Actual')
plt.xlabel('Predicted')

task.get_logger().report_matplotlib_figure(
    title="Confusion Matrix",
    series="Final Evaluation",
    figure=fig
)

model_save_path = hyperparams["model_save_path"]
trainer.save_model(model_save_path)

task.upload_artifact(name="model_directory", artifact_object=model_save_path)

output_model = OutputModel(
    task=task,
    framework="PyTorch",
    name=hyperparams["model_name"],
    tags=[hyperparams["model_version"]] + hyperparams["model_tags"]
)

output_model.update_weights(
    weights_filename=model_save_path,
    auto_delete_file=False
)

final_acc = accuracy_score(metrics_handler.final_labels, metrics_handler.final_preds)
final_f1 = f1_score(metrics_handler.final_labels, metrics_handler.final_preds, average="macro")

output_model.set_all_metadata(
    metadata={
        "accuracy": {"value": final_acc, "type": "float"},
        "f1_score": {"value": final_f1, "type": "float"},
        "version": {"value": hyperparams["model_version"], "type": "str"}
    },
)

logger = task.get_logger()
logger.report_single_value(name="final_accuracy", value=final_acc)
logger.report_single_value(name="final_f1_macro", value=final_f1)