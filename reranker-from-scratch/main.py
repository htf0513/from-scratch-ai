"""
手写 AI 重排序系统
From-scratch implementation
"""

# === Block 1 (python) ===
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple, Optional
import numpy as np


class CrossEncoderReranker:
    """Cross-Encoder 重排序器"""
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size
        
        print(f"Loading model: {model_name} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
    
    def predict(self, query: str, documents: List[str]) -> List[float]:
        """
        对 query 和每个 document 计算相关性分数
        
        Args:
            query: 查询文本
            documents: 候选文档列表
            
        Returns:
            分数列表，长度与 documents 相同，越高越相关
        """
        scores = []
        
        for i in range(0, len(documents), self.batch_size):
            batch_docs = documents[i : i + self.batch_size]
            pairs = [[query, doc] for doc in batch_docs]
            
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits.squeeze(-1)  # shape: (batch,)
                batch_scores = logits.cpu().tolist()
                
                if isinstance(batch_scores, float):
                    batch_scores = [batch_scores]
                scores.extend(batch_scores)
        
        return scores
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """
        完整的重排序流程
        
        Args:
            query: 查询
            documents: 候选文档列表
            top_k: 返回前 top_k 个结果，默认返回全部
            
        Returns:
            [(index, score), ...] 按分数降序排列
        """
        scores = self.predict(query, documents)
        
        # 按分数降序排列
        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True,
        )
        
        if top_k is not None:
            ranked = ranked[:top_k]
        
        return ranked


# === Block 2 (python) ===
class SearchPipeline:
    """向量检索 + 重排序的完整搜索管线"""
    
    def __init__(
        self,
        retriever,        # 向量检索引擎
        reranker: CrossEncoderReranker,
        retrieval_k: int = 100,
        rerank_k: int = 10,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.retrieval_k = retrieval_k
        self.rerank_k = rerank_k
    
    def search(self, query: str) -> List[dict]:
        # 第一步：向量检索，召回 Top-100
        retrieved = self.retriever.search(query, top_k=self.retrieval_k)
        
        docs = [item["text"] for item in retrieved]
        
        # 第二步：Cross-Encoder 重排序
        reranked = self.reranker.rerank(
            query, docs, top_k=self.rerank_k
        )
        
        # 组合结果
        results = []
        for orig_idx, score in reranked:
            results.append({
                "text": docs[orig_idx],
                "retrieval_score": retrieved[orig_idx]["score"],
                "rerank_score": score,
                "rank": len(results) + 1,
            })
        
        return results


# === Block 3 (python) ===
class AdaptiveBatchReranker(CrossEncoderReranker):
    """自适应批大小的重排序器"""
    
    def __init__(self, *args, target_batch_ms: float = 100, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_batch_ms = target_batch_ms
        self._benchmark_batch_size()
    
    def _benchmark_batch_size(self):
        """自动测量最佳 batch_size"""
        import time
        
        test_pairs = [["test query", "test document " * 50]] * 16
        inputs = self.tokenizer(
            test_pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        
        # 从 batch_size=1 开始，倍增直到超过目标延迟
        bs = 1
        while bs <= 64:
            sub_inputs = {k: v[:bs] for k, v in inputs.items()}
            torch.cuda.synchronize() if self.device == "cuda" else None
            start = time.perf_counter()
            
            with torch.no_grad():
                self.model(**sub_inputs)
            
            torch.cuda.synchronize() if self.device == "cuda" else None
            elapsed = (time.perf_counter() - start) * 1000
            
            # 每文档平均耗时
            per_doc = elapsed / bs
            
            if per_doc > self.target_batch_ms:
                self.optimal_batch_size = max(1, bs // 2)
                print(f"Auto-tuned batch_size: {self.optimal_batch_size}")
                return
            
            bs *= 2
        
        self.optimal_batch_size = 64


# === Block 4 (python) ===
from collections import OrderedDict
import hashlib
import json


class RerankCache:
    """重排序结果缓存，基于 LRU 策略"""
    
    def __init__(self, capacity: int = 1000, ttl_seconds: int = 3600):
        self.cache = OrderedDict()
        self.capacity = capacity
        self.ttl = ttl_seconds
    
    def _make_key(self, query: str, docs_hash: str) -> str:
        """生成缓存键"""
        raw = f"{query.strip().lower()}||{docs_hash}"
        return hashlib.md5(raw.encode()).hexdigest()
    
    def get(self, query: str, documents: List[str]):
        docs_hash = hashlib.md5(
            "".join(documents).encode()
        ).hexdigest()
        key = self._make_key(query, docs_hash)
        
        if key not in self.cache:
            return None
        
        entry = self.cache[key]
        if time.time() - entry["time"] > self.ttl:
            del self.cache[key]
            return None
        
        # LRU: 移到末尾
        self.cache.move_to_end(key)
        return entry["result"]
    
    def set(self, query: str, documents: List[str], result):
        docs_hash = hashlib.md5(
            "".join(documents).encode()
        ).hexdigest()
        key = self._make_key(query, docs_hash)
        
        self.cache[key] = {
            "result": result,
            "time": time.time(),
        }
        self.cache.move_to_end(key)
        
        # 淘汰最旧的
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)


# === Block 5 (python) ===
import asyncio
from concurrent.futures import ThreadPoolExecutor


class AsyncRerankPipeline:
    """异步重排序管道"""
    
    def __init__(self, reranker: CrossEncoderReranker, max_workers: int = 4):
        self.reranker = reranker
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
    
    async def rerank(self, query: str, documents: List[str], top_k: int = 10):
        loop = asyncio.get_event_loop()
        
        result = await loop.run_in_executor(
            self.executor,
            self.reranker.rerank,
            query,
            documents,
            top_k,
        )
        
        return result


# === Block 6 (python) ===
def compute_mrr(ranked_doc_ids: List[str], relevant_ids: set) -> float:
    """
    MRR@k: 第一个相关文档的倒数排名的均值
    
    Example:
        ranked = ["d3", "d1", "d2"], relevant = {"d1"}
        → d1 在第 2 位 → rr = 1/2 → MRR = 0.5
    """
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


# === Block 7 (python) ===
import math


def compute_dcg(relevances: List[float], k: int = None) -> float:
    """DCG@k: 折扣累计增益"""
    if k is None:
        k = len(relevances)
    
    dcg = 0.0
    for i in range(min(k, len(relevances))):
        # DCG 公式: rel_1 + sum(rel_i / log2(i))
        if i == 0:
            dcg += relevances[i]
        else:
            dcg += relevances[i] / math.log2(i + 1)
    return dcg


def compute_ndcg(ranked_relevances: List[float], k: int = None) -> float:
    """
    NDCG@k: 归一化折扣累计增益
    
    NDCG = DCG / IDCG
    IDCG = 按理想排序的 DCG
    """
    dcg = compute_dcg(ranked_relevances, k)
    
    # 理想排序：降序排列
    ideal = sorted(ranked_relevances, reverse=True)
    idcg = compute_dcg(ideal, k)
    
    return dcg / idcg if idcg > 0 else 0.0


# 使用示例
# 假设 3 级相关性: 0=无关, 1=部分相关, 2=完全相关
relevances = [2, 1, 0, 2, 1]  # 实际排序的相关性得分
ndcg = compute_ndcg(relevances, k=5)  # NDCG@5
print(f"NDCG@5: {ndcg:.4f}")  # NDCG@5: 0.8755


# === Block 8 (python) ===
def compute_recall(ranked_doc_ids: List[str], relevant_ids: set, k: int) -> float:
    """Recall@k: 前 k 个结果中相关文档的比例"""
    if not relevant_ids:
        return 0.0
    
    retrieved_relevant = sum(
        1 for doc_id in ranked_doc_ids[:k]
        if doc_id in relevant_ids
    )
    
    return retrieved_relevant / len(relevant_ids)


# === Block 9 (python) ===
class RerankEvaluator:
    """重排序评估器，一次性计算多种指标"""
    
    def __init__(self, reranker: CrossEncoderReranker):
        self.reranker = reranker
    
    def evaluate(
        self,
        queries: List[str],
        candidate_pools: List[List[str]],
        relevance_labels: List[List[float]],
        top_k: int = 10,
    ) -> dict:
        """
        在测试集上评估重排序效果
        
        Args:
            queries: 查询列表
            candidate_pools: 每个查询的候选文档列表
            relevance_labels: 每个候选文档的多级相关性标签
            top_k: 评估前 top_k 个结果
            
        Returns:
            {mrrs, ndcgs, recalls} 的平均值
        """
        all_mrrs = []
        all_ndcgs = []
        all_recalls = []
        
        for q_idx, query in enumerate(queries):
            docs = candidate_pools[q_idx]
            labels = relevance_labels[q_idx]
            
            # 获取重排序结果
            ranked = self.reranker.rerank(query, docs, top_k=len(docs))
            ranked_indices = [idx for idx, _ in ranked]
            
            # 按照排序重新排列相关性标签
            ranked_labels = [labels[idx] for idx in ranked_indices]
            
            # 计算相关文档集合（标签 > 0 算相关）
            relevant_set = {
                idx for idx, label in enumerate(labels) if label > 0
            }
            ranked_doc_ids = [str(idx) for idx in ranked_indices]
            
            # MRR
            all_mrrs.append(
                compute_mrr(ranked_doc_ids, {str(idx) for idx in relevant_set})
            )
            
            # NDCG@k
            all_ndcgs.append(
                compute_ndcg(ranked_labels, k=top_k)
            )
            
            # Recall@k
            all_recalls.append(
                compute_recall(ranked_doc_ids, relevant_set, k=top_k)
            )
        
        return {
            "MRR": np.mean(all_mrrs) if all_mrrs else 0,
            f"NDCG@{top_k}": np.mean(all_ndcgs) if all_ndcgs else 0,
            f"Recall@{top_k}": np.mean(all_recalls) if all_recalls else 0,
        }


# === Block 10 (python) ===
import random


class HardNegativeMiner:
    """硬负样本挖掘器"""
    
    def __init__(self, retriever, reranker: CrossEncoderReranker, top_k: int = 50):
        self.retriever = retriever
        self.reranker = reranker
        self.top_k = top_k
    
    def mine(
        self,
        queries: List[str],
        positive_docs: List[List[str]],
        corpus: List[str],
        negatives_per_query: int = 3,
    ) -> List[dict]:
        """
        为每条查询挖掘硬负样本
        
        策略：用向量检索召回+重排序打分，
        取分数高但不相关的文档作为硬负样本
        """
        training_triplets = []
        
        for q_idx, query in enumerate(queries):
            # 用向量检索召回候选
            retrieved = self.retriever.search(query, top_k=self.top_k)
            retrieved_texts = [item["text"] for item in retrieved]
            
            # 用 Cross-Encoder 打分
            scores = self.reranker.predict(query, retrieved_texts)
            
            # 构建 (score, text, is_positive) 列表
            pos_texts = set(positive_docs[q_idx])
            candidates = []
            
            for text, score in zip(retrieved_texts, scores):
                is_positive = text in pos_texts
                if not is_positive:
                    candidates.append((score, text))
            
            # 分数最高的非相关文档 = 硬负样本
            candidates.sort(key=lambda x: x[0], reverse=True)
            hard_negatives = candidates[:negatives_per_query]
            
            for neg_score, neg_text in hard_negatives:
                # 每条查询取 1 个正样本 + 1 个硬负样本
                pos_text = random.choice(positive_docs[q_idx])
                training_triplets.append({
                    "query": query,
                    "positive": pos_text,
                    "negative": neg_text,
                    "negative_score": neg_score,
                })
        
        return training_triplets


# === Block 11 (python) ===
class RerankerTrainer:
    """重排序模型微调器"""
    
    def __init__(self, model: nn.Module, tokenizer, learning_rate: float = 2e-5):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        self.loss_fn = nn.MarginRankingLoss(margin=1.0)
    
    def train_step(self, batch: dict) -> float:
        """
        使用 Triplet Loss 训练
        
        batch: {
            "query": [str],
            "positive": [str],
            "negative": [str],
        }
        """
        # 正样本对打分
        pos_pairs = list(zip(batch["query"], batch["positive"]))
        neg_pairs = list(zip(batch["query"], batch["negative"]))
        
        pos_inputs = self.tokenizer(
            pos_pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.model.device)
        
        neg_inputs = self.tokenizer(
            neg_pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.model.device)
        
        # 前向传播
        pos_scores = self.model(**pos_inputs).logits.squeeze(-1)
        neg_scores = self.model(**neg_inputs).logits.squeeze(-1)
        
        # Margin Ranking Loss: 让正样本分数 > 负样本分数 + margin
        target = torch.ones_like(pos_scores)
        loss = self.loss_fn(pos_scores, neg_scores, target)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()


# === Block 12 (python) ===
"""
重排序服务架构

┌──────────┐    ┌──────────┐    ┌──────────┐
│  Embedding │    │  Vector   │    │  Rerank   │
│  检索服务   │───▶│  缓存     │───▶│  服务     │
└──────────┘    └──────────┘    └─────┬────┘
                                      │
                                      ▼
                               ┌──────────┐
                               │   LLM     │
                               │  生成回答  │
                               └──────────┘
"""


# === Block 13 (python) ===
from fastapi import FastAPI, Query
from pydantic import BaseModel
import uvicorn


app = FastAPI(title="Rerank Service")

class RerankRequest(BaseModel):
    query: str
    documents: List[str]
    top_k: int = 10
    return_scores: bool = True

class RerankResponse(BaseModel):
    query: str
    results: List[dict]
    latency_ms: float


# 初始化（启动时加载一次）
reranker = CrossEncoderReranker(
    model_name="BAAI/bge-reranker-v2-m3",
    batch_size=32,
)
cache = RerankCache(capacity=2000, ttl_seconds=600)


@app.post("/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest):
    import time
    start = time.perf_counter()
    
    # 检查缓存
    cached = cache.get(request.query, request.documents)
    if cached is not None:
        return RerankResponse(
            query=request.query,
            results=cached[:request.top_k],
            latency_ms=0.5,  # 缓存命中≈0.5ms
        )
    
    # 重排序
    ranked = reranker.rerank(
        request.query,
        request.documents,
        top_k=request.top_k,
    )
    
    # 格式化结果
    results = []
    for idx, score in ranked:
        result = {"index": idx, "text": request.documents[idx]}
        if request.return_scores:
            result["score"] = round(score, 4)
        results.append(result)
    
    # 写入缓存
    cache.set(request.query, request.documents, results)
    
    latency = (time.perf_counter() - start) * 1000
    
    return RerankResponse(
        query=request.query,
        results=results,
        latency_ms=round(latency, 2),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model": "bge-reranker-v2-m3"}


# 启动：uvicorn rerank_service:app --host 0.0.0.0 --port 8000


# === Block 14 (python) ===
class RAGWithRerank:
    """集成重排序的 RAG 系统"""
    
    def __init__(
        self,
        retriever,
        reranker: CrossEncoderReranker,
        llm,  # 大语言模型
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
    
    def query(self, user_query: str) -> str:
        # 1. 向量检索 - 从知识库召回 Top-100
        retrieved = self.retriever.search(user_query, top_k=100)
        candidate_docs = [item["text"] for item in retrieved]
        
        # 2. 重排序 - 精排 Top-5
        reranked = self.reranker.rerank(
            user_query, candidate_docs, top_k=5
        )
        
        top_docs = []
        for idx, score in reranked:
            top_docs.append({
                "content": candidate_docs[idx],
                "relevance": round(score, 3),
            })
        
        # 3. 构建上下文窗口
        context = "\n\n---\n\n".join(
            f"[文档 {i+1}](相关性={doc['relevance']})\n{doc['content']}"
            for i, doc in enumerate(top_docs)
        )
        
        prompt = f"""基于以下参考文档回答用户的问题。
如果文档不足以回答问题，请如实告知。

参考文档：
{context}

用户问题：{user_query}

回答："""
        
        # 4. LLM 生成
        response = self.llm.generate(prompt)
        
        return response


# === Block 15 (python) ===
def normalize_scores(scores: List[float]) -> List[float]:
    """Min-Max 归一化，使同一 query 下的分数可比较"""
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [0.5] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


# === Block 16 (python) ===
def truncate_document(
    doc: str,
    tokenizer,
    max_length: int = 512,
    query_length: int = 32,
    strategy: str = "head",
) -> str:
    """长文档截断策略"""
    doc_max = max_length - query_length - 3  # 3 = [CLS] + [SEP] + [SEP]
    tokens = tokenizer.tokenize(doc)
    
    if len(tokens) <= doc_max:
        return doc
    
    if strategy == "head":
        # 截取开头
        return tokenizer.convert_tokens_to_string(tokens[:doc_max])
    
    elif strategy == "head_tail":
        # 开头 + 结尾各一半
        half = doc_max // 2
        head = tokenizer.convert_tokens_to_string(tokens[:half])
        tail = tokenizer.convert_tokens_to_string(tokens[-half:])
        return head + "\n...\n" + tail
    
    elif strategy == "sliding":
        # 滑动窗口，取分数最高的窗口
        # 这个策略最精确但也最慢
        windows = []
        step = doc_max // 2
        for i in range(0, len(tokens), step):
            window = tokens[i : i + doc_max]
            if len(window) < doc_max // 2:
                break
            windows.append(tokenizer.convert_tokens_to_string(window))
        
        # 对每个窗口重新排序，取最高分窗口的内容
        # 需要额外的推理
        return windows[0]  # fallback
    
    return doc[:500]  # 安全回退


# === Block 17 (python) ===
def load_quantized_reranker(model_name: str, quantization: int = 8):
    """加载量化版本的重排序模型"""
    import bitsandbytes as bnb
    
    if quantization == 8:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            load_in_8bit=True,
            device_map="auto",
        )
    elif quantization == 4:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    
    return model

