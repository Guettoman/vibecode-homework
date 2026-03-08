"""
train.py - Скрипт для обучения модели анализа тональности сущностей
Основан на лучшей конфигурации из nlp-big.ipynb
"""

import torch
import torch.nn as nn
import pandas as pd
from transformers import (
    RobertaTokenizerFast,
    RobertaConfig,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import Dataset
from model import RobertaWithAspect
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomDataset(torch.utils.data.Dataset):
    """Кастомный датасет для обучения"""
    
    def __init__(self, data, tokenizer, max_length=448, entity_tags=None):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.entity_tags = entity_tags or ["PERSON", "ORGANIZATION", "PROFESSION", "COUNTRY", "NATIONALITY"]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        sentence = row.get("sentence", "")
        entity = row.get("entity", "")
        entity_tag = row.get("entity_tag", "PERSON")
        label = row.get("label", 1)
        
        entity_lower = entity.lower()
        sentence_lower = sentence.lower()
        start_pos = sentence_lower.find(entity_lower)
        
        if start_pos != -1:
            end_pos = start_pos + len(entity)
            prepared_text = (
                sentence[:start_pos] + 
                f"[{entity_tag}_START] {entity} [{entity_tag}_END] " + 
                sentence[end_pos:]
            )
        else:
            prepared_text = f"[{entity_tag}_START] {entity} [{entity_tag}_END] {sentence}"
        
        encoding = self.tokenizer(
            prepared_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True
        )
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


def compute_metrics(p):
    """Вычисление метрик качества"""
    logits, label_ids = p
    predictions = logits.argmax(-1)
    
    return {
        "accuracy": accuracy_score(label_ids, predictions),
        "f1_macro": f1_score(label_ids, predictions, average='macro'),
        "precision_macro": precision_score(label_ids, predictions, average='macro'),
        "recall_macro": recall_score(label_ids, predictions, average='macro'),
    }


def train_model(
    train_path: str,
    val_path: str,
    output_dir: str = "models/best_model",
    num_epochs: int = 4,
    batch_size: int = 8,
    learning_rate: float = 15e-6
):
    """
    Обучение модели.
    
    Args:
        train_path: Путь к тренировочным данным
        val_path: Путь к валидационным данным
        output_dir: Путь для сохранения модели
        num_epochs: Количество эпох
        batch_size: Размер батча
        learning_rate: Learning rate
    """
    logger.info("Загрузка данных...")
    train_data = pd.read_csv(train_path, encoding='utf-8', delimiter="\t")
    val_data = pd.read_csv(val_path, encoding='utf-8', delimiter="\t")
    
    train_data["label"] = train_data.get("label", 1)
    val_data["label"] = val_data.get("label", 1)
    
    logger.info("Инициализация токенизатора...")
    tokenizer = RobertaTokenizerFast.from_pretrained("ai-forever/ruRoberta-large")
    
    entity_tags = ["PERSON", "ORGANIZATION", "PROFESSION", "COUNTRY", "NATIONALITY"]
    special_tokens = []
    for tag in entity_tags:
        special_tokens.extend([f"[{tag}_START]", f"[{tag}_END]"])
    
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    
    logger.info("Создание датасетов...")
    train_dataset = CustomDataset(train_data, tokenizer, max_length=448, entity_tags=entity_tags)
    val_dataset = CustomDataset(val_data, tokenizer, max_length=448, entity_tags=entity_tags)
    
    logger.info("Инициализация модели...")
    config = RobertaConfig.from_pretrained("ai-forever/ruRoberta-large", num_labels=3)
    model = RobertaWithAspect.from_pretrained("ai-forever/ruRoberta-large", config=config)
    model.resize_token_embeddings(len(tokenizer))
    
    all_tag_start_ids = []
    for tag in entity_tags:
        tag_start_id = tokenizer.convert_tokens_to_ids(f"[{tag}_START]")
        all_tag_start_ids.append(tag_start_id)
    model.set_tag_start_ids(all_tag_start_ids)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        warmup_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        report_to="none",
        fp16=True if torch.cuda.is_available() else False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    
    logger.info("Начало обучения...")
    trainer.train()
    
    logger.info(f"Сохранение модели в {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    logger.info("Обучение завершено!")
    
    eval_result = trainer.evaluate()
    logger.info(f"Результаты на валидации: {eval_result}")
    
    return model, tokenizer, eval_result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Обучение модели Entity Sentiment Analysis")
    parser.add_argument("--train", type=str, default="data/train_data.csv", help="Путь к тренировочным данным")
    parser.add_argument("--val", type=str, default="data/validation_data_labeled.csv", help="Путь к валидационным данным")
    parser.add_argument("--output", type=str, default="models/best_model", help="Путь для сохранения модели")
    parser.add_argument("--epochs", type=int, default=4, help="Количество эпох")
    parser.add_argument("--batch_size", type=int, default=8, help="Размер батча")
    parser.add_argument("--lr", type=float, default=15e-6, help="Learning rate")
    
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    train_model(
        train_path=args.train,
        val_path=args.val,
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )