"""
model.py - Модуль для загрузки модели и выполнения предсказаний
Основан на лучшей архитектуре из nlp-big.ipynb (ruRoberta-large + special tokens)
"""

import torch
import torch.nn as nn
from transformers import (
    RobertaTokenizerFast,
    RobertaConfig,
    RobertaModel,
    RobertaPreTrainedModel
)
from typing import List, Dict, Union, Tuple
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RobertaWithAspect(RobertaPreTrainedModel):
    """
    Кастомная модель для анализа тональности сущностей.
    Использует специальные токены для выделения сущности и предсказания на их основе.
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModel(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.register_buffer("tag_start_ids", None)
        self.init_weights()
    
    def set_tag_start_ids(self, tag_start_ids: List[int]):
        """Установка ID токенов [TAG_START]"""
        self.tag_start_ids = torch.tensor(tag_start_ids, dtype=torch.long, device=self.device)
    
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        sequence_output = outputs.last_hidden_state
        batch_size, seq_len, hidden_size = sequence_output.shape
        
        entity_positions = []
        
        for i in range(batch_size):
            found = False
            if self.tag_start_ids is not None:
                for tag_id in self.tag_start_ids:
                    positions = (input_ids[i] == tag_id).nonzero(as_tuple=True)
                    if len(positions[0]) > 0:
                        pos = positions[0][0].item()
                        entity_emb = sequence_output[i, pos].unsqueeze(0)
                        entity_positions.append(entity_emb)
                        found = True
                        break
            
            if not found:
                entity_emb = sequence_output[i, 0].unsqueeze(0)
                entity_positions.append(entity_emb)
        
        entity_embeddings = torch.cat(entity_positions, dim=0)
        logits = self.classifier(entity_embeddings)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.num_labels), labels.view(-1))
        
        return {
            "loss": loss,
            "logits": logits,
        }


class Predictor:
    """
    Класс для загрузки модели и выполнения предсказаний.
    """
    
    LABELS = {0: "negative", 1: "neutral", 2: "positive"}
    LABELS_RU = {0: "негативная", 1: "нейтральная", 2: "позитивная"}
    
    def __init__(self, model_path: str = "models/best_model"):
        """
        Инициализация предиктора.
        
        Args:
            model_path: Путь к папке с сохранённой моделью
        """
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = 448
        self.entity_tags = ["PERSON", "ORGANIZATION", "PROFESSION", "COUNTRY", "NATIONALITY"]
        
        logger.info(f"Инициализация Predictor на устройстве: {self.device}")
    
    def load_model(self):
        """Загрузка модели и токенизатора"""
        try:
            logger.info(f"Загрузка модели из {self.model_path}")
            
            self.tokenizer = RobertaTokenizerFast.from_pretrained(self.model_path)
            config = RobertaConfig.from_pretrained(self.model_path)
            config.num_labels = 3
            
            self.model = RobertaWithAspect.from_pretrained(self.model_path, config=config)
            self.model.to(self.device)
            self.model.eval()
            
            all_tag_start_ids = []
            for tag in self.entity_tags:
                tag_start_id = self.tokenizer.convert_tokens_to_ids(f"[{tag}_START]")
                all_tag_start_ids.append(tag_start_id)
            
            self.model.set_tag_start_ids(all_tag_start_ids)
            
            logger.info("Модель успешно загружена")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка загрузки модели: {e}")
            return False
    
    def prepare_text(self, sentence: str, entity: str, entity_tag: str) -> str:
        """
        Подготовка текста с добавлением специальных токенов вокруг сущности.
        
        Args:
            sentence: Исходное предложение
            entity: Сущность для анализа
            entity_tag: Тип сущности
            
        Returns:
            Текст с добавленными специальными токенами
        """
        entity_lower = entity.lower()
        sentence_lower = sentence.lower()
        
        start_pos = sentence_lower.find(entity_lower)
        
        if start_pos != -1:
            end_pos = start_pos + len(entity)
            new_sentence = (
                sentence[:start_pos] + 
                f"[{entity_tag}_START] {entity} [{entity_tag}_END] " + 
                sentence[end_pos:]
            )
        else:
            new_sentence = f"[{entity_tag}_START] {entity} [{entity_tag}_END] {sentence}"
        
        return new_sentence
    
    def predict(
        self, 
        sentence: str, 
        entity: str, 
        entity_tag: str = "PERSON"
    ) -> Dict[str, Union[str, float, List[float]]]:
        """
        Предсказание тональности для сущности в тексте.
        
        Args:
            sentence: Предложение/новость
            entity: Сущность для анализа
            entity_tag: Тип сущности (PERSON, ORGANIZATION, PROFESSION, COUNTRY, NATIONALITY)
            
        Returns:
            Словарь с результатом предсказания
        """
        if self.model is None or self.tokenizer is None:
            self.load_model()
        
        try:
            prepared_text = self.prepare_text(sentence, entity, entity_tag)
            
            encoding = self.tokenizer(
                prepared_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
                add_special_tokens=True
            )
            
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                logits = outputs["logits"]
                probabilities = torch.softmax(logits, dim=1)
                prediction = torch.argmax(logits, dim=1).item()
            
            probs = probabilities[0].cpu().numpy().tolist()
            
            result = {
                "sentiment": self.LABELS[prediction],
                "sentiment_ru": self.LABELS_RU[prediction],
                "confidence": float(max(probs)),
                "probabilities": {
                    "negative": float(probs[0]),
                    "neutral": float(probs[1]),
                    "positive": float(probs[2])
                },
                "input": {
                    "sentence": sentence,
                    "entity": entity,
                    "entity_tag": entity_tag
                },
                "prepared_text": prepared_text
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка предсказания: {e}")
            return {
                "error": str(e),
                "sentiment": "unknown",
                "sentiment_ru": "ошибка"
            }
    
    def predict_batch(
        self, 
        data: List[Dict[str, str]]
    ) -> List[Dict[str, Union[str, float, List[float]]]]:
        """
        Пакетное предсказание для нескольких примеров.
        
        Args:
            data: Список словарей с ключами sentence, entity, entity_tag
            
        Returns:
            Список результатов предсказаний
        """
        results = []
        for item in data:
            result = self.predict(
                sentence=item.get("sentence", ""),
                entity=item.get("entity", ""),
                entity_tag=item.get("entity_tag", "PERSON")
            )
            results.append(result)
        return results


if __name__ == "__main__":
    predictor = Predictor()
    predictor.load_model()
    
    test_result = predictor.predict(
        sentence="Президент России выступил с важным заявлением.",
        entity="Президент России",
        entity_tag="PERSON"
    )
    
    print(f"Результат: {test_result['sentiment_ru']}")
    print(f"Уверенность: {test_result['confidence']:.2%}")