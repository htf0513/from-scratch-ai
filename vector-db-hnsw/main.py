"""
手写 AI 向量数据库
From-scratch implementation
"""

# === Block 1 (python) ===
import numpy as np

def brute_force_search(vectors, query, k=10):
    """暴力搜索：计算 query 与所有向量的相似度"""
    scores = []
    for i, vec in enumerate(vectors):
        # 余弦相似度
        score = np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec))
        scores.append((i, score))
    # 取 top-k
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:k]


# === Block 2 (python) ===
import numpy as np
import heapq
from typing import List, Tuple, Set
from dataclasses import dataclass, field

@dataclass
class HNSWIndex:
    """HNSW 索引的核心数据结构"""
    dim: int                     # 向量维度
    M: int = 16                  # 最大连接数
    M_max: int = 16              # 每层最大连接数
    M_max0: int = 32             # 底层最大连接数（底层更稠密）
    ef_construction: int = 200   # 构建时的候选集大小
    ef_search: int = 50          # 搜索时的候选集大小
    ml: float = 1.0 / np.log(16.0)  # 层高衰减因子
    
    # 存储结构
    vectors: List[np.ndarray] = field(default_factory=list)  # 所有向量
    graphs: List[List[Set[int]]] = field(default_factory=list)  # 每层的邻接表
    entry_point: int = -1        # 入口节点 ID
    max_level: int = -1          # 当前最高层
    
    def _random_level(self) -> int:
        """随机生成节点的层高，服从几何分布"""
        level = int(-np.log(np.random.random()) * self.ml)
        return min(level, 32)  # 限制最大层高


# === Block 3 (python) ===
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦相似度"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """计算欧氏距离（用于搜索时作为排序依据）"""
    return float(np.linalg.norm(a - b))

def _distance(self, a_idx: int, b_idx: int) -> float:
    """计算两个向量间的距离"""
    return euclidean_distance(self.vectors[a_idx], self.vectors[b_idx])


# === Block 4 (python) ===
def _search_layer(self, query: np.ndarray, entry_points: List[int],
                  ef: int, layer: int) -> List[Tuple[float, int]]:
    """
    在单层内搜索最近邻（贪心 + 动态候选集）
    
    Args:
        query: 查询向量
        entry_points: 入口节点列表
        ef: 候选集大小
        layer: 层数
    
    Returns:
        按距离排序的 (距离, 节点ID) 列表
    """
    # 使用集合记录已访问节点
    visited = set(entry_points)
    
    # 候选队列（最小堆）：距离越大优先级越低
    candidates = []
    for ep in entry_points:
        dist = self._distance(ep, -1)  # -1 表示 query（暂用临时处理）
        heapq.heappush(candidates, (dist, ep))
    
    # 结果队列（最大堆，存最好的结果）
    # 先将入口节点加入结果
    result = [(self._distance(ep, -1), ep) for ep in entry_points]
    heapq.heapify(result)
    
    while candidates:
        # 取出最近的候选节点
        dist_c, c = heapq.heappop(candidates)
        
        # 获取结果队列中的最远距离
        dist_f, _ = result[0] if result else (float('inf'), -1)
        
        # 如果候选节点的距离已经大于结果中最远的，停止搜索
        if dist_c > dist_f:
            break
        
        # 遍历当前节点的邻居
        for neighbor in self.graphs[layer][c]:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            
            dist_n = self._distance(neighbor, -1)
            
            # 如果结果队列未满，直接加入
            if len(result) < ef:
                heapq.heappush(result, (-dist_n, neighbor))  # 用负数模拟最大堆
                heapq.heappush(candidates, (dist_n, neighbor))
            elif dist_n < -result[0][0]:  # 比结果中最远的更近
                heapq.heapreplace(result, (-dist_n, neighbor))
                heapq.heappush(candidates, (dist_n, neighbor))
    
    # 转换为有序列表（按距离升序）
    sorted_results = sorted([(-d, idx) for d, idx in result], key=lambda x: x[0])
    return sorted_results[:ef]


def search(self, query: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
    """
    分层搜索：从最高层开始，逐层下降，到底层精确搜索
    
    Args:
        query: 查询向量
        k: 返回结果数量
    
    Returns:
        [(节点ID, 距离), ...]
    """
    if self.entry_point == -1:
        return []
    
    # 临时存储 query 向量，方便距离计算
    self.vectors.append(query)
    query_idx = len(self.vectors) - 1
    
    # 跟踪距离函数使用 query_idx
    def dist_between(a, b):
        return euclidean_distance(self.vectors[a], self.vectors[b])
    self._distance = dist_between
    
    # 阶段 1：从最高层搜索到第 1 层（找到最佳入口点）
    curr_ep = self.entry_point
    for level in range(self.max_level, 0, -1):
        # 贪心搜索：只找最近的一个节点
        changed = True
        while changed:
            changed = False
            curr_dist = dist_between(curr_ep, query_idx)
            for neighbor in self.graphs[level][curr_ep]:
                nd = dist_between(neighbor, query_idx)
                if nd < curr_dist:
                    curr_dist = nd
                    curr_ep = neighbor
                    changed = True
    
    # 阶段 2：在底层（layer 0）使用 ef_search 进行精细搜索
    candidates = self._search_layer(
        query=query,
        entry_points=[curr_ep],
        ef=max(self.ef_search, k),
        layer=0
    )
    
    # 移除临时 query
    self.vectors.pop()
    
    return [(idx, dist) for dist, idx in candidates[:k]]


# === Block 5 (python) ===
class HNSW:
    """完整的 HNSW 实现"""
    
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200,
                 ef_search: int = 50):
        self.dim = dim
        self.M = M
        self.M_max = M
        self.M_max0 = 2 * M  # 底层连接数翻倍
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.ml = 1.0 / np.log(M)
        
        self.vectors = []  # 向量存储
        self.graphs = []   # 分层图
        self.entry_point = -1
        self.max_level = -1
    
    def dist(self, a_idx: int, b_idx: int) -> float:
        """计算两个节点的欧氏距离"""
        return float(np.linalg.norm(self.vectors[a_idx] - self.vectors[b_idx]))
    
    def _random_level(self) -> int:
        return int(-np.log(np.random.random()) * self.ml)
    
    def _search_layer(self, ep_id: int, query_idx: int, ef: int,
                      layer: int) -> List[Tuple[float, int]]:
        """
        在指定层搜索，返回 ef 个候选结果
        
        Args:
            ep_id: 入口节点
            query_idx: query 在 vectors 中的索引
            ef: 候选集大小
            layer: 层数
        
        Returns:
            [(距离, 节点ID), ...] 按距离升序
        """
        visited = {ep_id}
        
        # 候选队列（最小堆）
        candidates = []
        init_dist = self.dist(ep_id, query_idx)
        heapq.heappush(candidates, (init_dist, ep_id))
        
        # 结果队列（用列表 + 动态维护最远距离）
        results = [(init_dist, ep_id)]
        heapq.heapify(results)  # 最小堆，results[0] 是最近的点
        
        # 为了快速获取最远距离，用另一个最大堆（存入负数）
        far_results = [(-init_dist, ep_id)]
        heapq.heapify(far_results)
        
        while candidates:
            d_c, c = heapq.heappop(candidates)
            
            # 如果当前候选距离比结果中最远的还远，停止
            d_farthest = -far_results[0][0]
            if d_c > d_farthest:
                break
            
            # 遍历邻居
            for neighbor in self.graphs[layer][c]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                
                d_n = self.dist(neighbor, query_idx)
                
                if len(results) < ef:
                    heapq.heappush(results, (d_n, neighbor))
                    heapq.heappush(far_results, (-d_n, neighbor))
                    heapq.heappush(candidates, (d_n, neighbor))
                elif d_n < -far_results[0][0]:
                    # 替换最远的结果
                    _, old_far = heapq.heapreplace(far_results, (-d_n, neighbor))
                    heapq.heappush(candidates, (d_n, neighbor))
                    
                    # 同步更新 results
                    # 这里有个工程细节：我们需要从 results 中移除旧的最远点
                    # 简单做法是重新构建 results
                    # 但为了性能，我们只更新 far_results
                    # results 在返回时重建
                    pass
        
        # 从 far_results 重建有序结果
        all_items = [(d, idx) for d, idx in zip(
            [-f[0] for f in far_results], [f[1] for f in far_results])]
        all_items.sort(key=lambda x: x[0])
        return all_items[:ef]


# === Block 6 (python) ===
def add_vector(self, vector: np.ndarray) -> int:
    """向索引中添加一个向量
    
    Returns:
        新节点的 ID
    """
    # 1. 确定新节点的层高
    node_level = self._random_level()
    node_id = len(self.vectors)
    self.vectors.append(vector)
    
    # 2. 扩展图结构
    while len(self.graphs) <= node_level:
        self.graphs.append([])  # 新增一层
    for level in range(node_level + 1):
        while len(self.graphs[level]) <= node_id:
            self.graphs[level].append(set())
    
    # 3. 如果是第一个节点
    if self.entry_point == -1:
        self.entry_point = node_id
        self.max_level = node_level
        return node_id
    
    # 4. 从最高层搜索到新节点的层高
    curr_ep = self.entry_point
    for level in range(self.max_level, node_level, -1):
        # 贪心搜索最近邻
        changed = True
        while changed:
            changed = False
            curr_dist = self.dist(curr_ep, node_id)
            for neighbor in self.graphs[level][curr_ep]:
                nd = self.dist(neighbor, node_id)
                if nd < curr_dist:
                    curr_dist = nd
                    curr_ep = neighbor
                    changed = True
    
    # 5. 逐层插入连接
    for level in range(min(node_level, self.max_level), -1, -1):
        # 在当前层搜索 ef_construction 个候选
        candidates = self._search_layer(curr_ep, node_id,
                                        self.ef_construction, level)
        
        # 选择 M 个最近邻居建立双向连接
        neighbors = [nid for _, nid in candidates[:self.M]]
        max_conn = self.M_max0 if level == 0 else self.M_max
        
        for neighbor_id in neighbors:
            self.graphs[level][node_id].add(neighbor_id)
            self.graphs[level][neighbor_id].add(node_id)
        
        # 修剪超载的节点
        for neighbor_id in neighbors:
            if len(self.graphs[level][neighbor_id]) > max_conn:
                self._shrink_connections(neighbor_id, level, max_conn)
        
        # 更新入口点（如果新节点在更高层）
        curr_ep = neighbors[0] if neighbors else curr_ep
    
    # 6. 更新全局入口点
    if node_level > self.max_level:
        self.entry_point = node_id
        self.max_level = node_level
    
    return node_id


# === Block 7 (python) ===
def _shrink_connections(self, node_id: int, level: int, max_conn: int):
    """
    修剪节点的连接：保留最近且最"有用"的连接
    
    核心思想：保留那些能提供不同方向的连接，避免冗余
    """
    neighbors = list(self.graphs[level][node_id])
    if len(neighbors) <= max_conn:
        return
    
    neighbor_dists = [(self.dist(node_id, n), n) for n in neighbors]
    neighbor_dists.sort()  # 按距离升序
    
    # 选择策略：贪心选择，优先保留近的，但避免方向冗余
    selected = []
    for dist, nid in neighbor_dists:
        if len(selected) >= max_conn:
            break
        
        # 检查 nid 是否与已选择的某个邻居过于接近（方向冗余）
        redundant = False
        for s_dist, sid in selected:
            if self.dist(nid, sid) < dist * 0.5:  # 两个邻居太近
                redundant = True
                break
        
        if not redundant:
            selected.append((dist, nid))
    
    # 如果贪心选择不够填满，直接用最近的那些
    if len(selected) < max_conn:
        selected = neighbor_dists[:max_conn]
    
    self.graphs[level][node_id] = set([nid for _, nid in selected])
    
    # 反向边也要断开
    current_neighbors = set([nid for _, nid in selected])
    for nid in neighbors:
        if nid not in current_neighbors:
            self.graphs[level][nid].discard(node_id)


# === Block 8 (python) ===
import json
import pickle
from typing import Optional, List, Any

class VectorDatabase:
    """
    完整的向量数据库引擎
    - 使用 HNSW 索引加速检索
    - 支持元数据存储与过滤
    - 支持持久化到磁盘
    """
    
    def __init__(self, dim: int = 768, M: int = 16, 
                 ef_construction: int = 200, ef_search: int = 50,
                 index_type: str = 'hnsw'):
        self.dim = dim
        self.index = HNSW(dim, M, ef_construction, ef_search)
        self.metadata: List[Optional[dict]] = []  # 每条数据的元数据
        self.id_map: List[int] = []  # 内部 ID → 用户 ID
        self.next_uid = 0
    
    def insert(self, vector: List[float], metadata: Optional[dict] = None,
               uid: Optional[int] = None) -> int:
        """
        插入一条向量数据
        
        Args:
            vector: 向量数据
            metadata: 关联的元数据（文本、标签等）
            uid: 用户指定的 ID（可选）
        
        Returns:
            内部 ID
        """
        vec = np.array(vector, dtype=np.float32)
        if vec.shape[0] != self.dim:
            raise ValueError(f"向量维度错误: 期望 {self.dim}, 实际 {vec.shape[0]}")
        
        internal_id = self.index.add_vector(vec)
        
        if uid is None:
            uid = self.next_uid
            self.next_uid += 1
        
        # 确保 metadata 和 id_map 长度一致
        while len(self.metadata) <= internal_id:
            self.metadata.append(None)
        while len(self.id_map) <= internal_id:
            self.id_map.append(-1)
        
        self.metadata[internal_id] = metadata or {}
        self.id_map[internal_id] = uid
        
        return internal_id
    
    def batch_insert(self, vectors: List[List[float]], 
                     metadata_list: Optional[List[dict]] = None) -> List[int]:
        """批量插入"""
        ids = []
        for i, vec in enumerate(vectors):
            meta = metadata_list[i] if metadata_list else None
            ids.append(self.insert(vec, meta))
        return ids
    
    def search(self, query_vector: List[float], k: int = 10,
               filter_fn: Optional[callable] = None) -> List[dict]:
        """
        搜索最近邻向量
        
        Args:
            query_vector: 查询向量
            k: 返回结果数
            filter_fn: 元数据过滤函数（可选）
        
        Returns:
            [{"id": uid, "distance": float, "metadata": dict}, ...]
        """
        query = np.array(query_vector, dtype=np.float32)
        results = self.index.search(query, k * 3)  # 搜索更多候选
        
        filtered_results = []
        for dist, internal_id in results:
            if internal_id >= len(self.metadata):
                continue
            meta = self.metadata[internal_id]
            uid = self.id_map[internal_id]
            
            # 应用过滤函数
            if filter_fn and not filter_fn(meta):
                continue
            
            filtered_results.append({
                "id": uid,
                "distance": float(dist),
                "metadata": meta
            })
            
            if len(filtered_results) >= k:
                break
        
        return filtered_results
    
    def save(self, path: str):
        """持久化到磁盘"""
        data = {
            "dim": self.dim,
            "metadata": self.metadata,
            "id_map": self.id_map,
            "next_uid": self.next_uid,
            "vectors": [v.tolist() for v in self.index.vectors],
            "graph_structure": {
                "entry_point": self.index.entry_point,
                "max_level": self.index.max_level,
                "M": self.index.M,
                "graphs": [[list(n) for n in layer] 
                          for layer in self.index.graphs]
            }
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"数据库已保存到 {path}（{len(self.metadata)} 条记录）")
    
    @classmethod
    def load(cls, path: str) -> 'VectorDatabase':
        """从磁盘加载"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        db = cls(dim=data["dim"])
        db.metadata = data["metadata"]
        db.id_map = data["id_map"]
        db.next_uid = data["next_uid"]
        
        # 恢复索引
        gs = data["graph_structure"]
        db.index.entry_point = gs["entry_point"]
        db.index.max_level = gs["max_level"]
        db.index.vectors = [np.array(v, dtype=np.float32) 
                           for v in data["vectors"]]
        
        # 恢复图结构
        for layer_nodes in gs["graphs"]:
            db.index.graphs.append([set(n) for n in layer_nodes])
        
        print(f"已从 {path} 加载数据库（{len(db.metadata)} 条记录）")
        return db


# === Block 9 (python) ===
# 实战：构建一个小型语义搜索引擎

# 1. 准备数据
documents = [
    "HNSW 是一种高效的向量索引算法，基于分层可导航小世界图",
    "HNSW 搜索时从最高层开始，逐层下降到底层",
    "Transformer 是当前大模型的核心架构",
    "注意力机制让模型能够关注输入序列的重要部分",
    "RAG 通过检索增强大模型的生成能力",
    "向量嵌入是将文本转换为数值向量的技术",
    "余弦相似度是衡量向量间相似度的常用方法",
    "欧氏距离在低维空间效果较好，高维空间存在维度灾难问题",
    "Faiss 是 Meta 开源的向量检索库，内置多种索引算法",
    "向量数据库在大模型应用中扮演着记忆系统的角色",
]

# 2. 需要使用嵌入模型生成向量
# 这里用简单的词袋模型 + TF-IDF 模拟（生产环境中请用 Sentence-BERT 等）
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=64)
vectors = vectorizer.fit_transform(documents).toarray()

# 3. 创建向量数据库并插入数据
db = VectorDatabase(dim=64, M=8, ef_search=30)
for i, (doc, vec) in enumerate(zip(documents, vectors)):
    db.insert(vec.tolist(), {"text": doc, "source": "demo"})

# 4. 搜索
query = "向量数据库如何在大模型中使用？"
query_vec = vectorizer.transform([query]).toarray()[0]

results = db.search(query_vec.tolist(), k=3)
print(f"查询: {query}\n")
print("搜索结果:")
for r in results:
    print(f"  📄 {r['metadata']['text']}")
    print(f"     距离: {r['distance']:.4f}\n")


# === Block 10 (python) ===
from sentence_transformers import SentenceTransformer

# 加载嵌入模型（首次运行会自动下载）
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')

# 生成高质量向量嵌入
documents = [
    "HNSW 是一种高效的向量索引算法，基于分层可导航小世界图结构",
    "HNSW 搜索时从最高层开始，贪心下降到目标区域，再逐层精搜",
    "Transformer 是当前大模型的核心架构，基于自注意力机制",
    "注意力机制让模型能够关注输入序列中不同位置的重要信息",
    "RAG 通过检索增强大模型的生成能力，缓解幻觉问题",
    "向量嵌入是将文本转换为数值向量的技术，也称语义编码",
    "余弦相似度衡量两个向量方向上的相似程度，值域[-1,1]",
    "欧氏距离在低维空间效果较好，高维空间存在维度灾难",
    "Faiss 是 Meta 开源的向量检索库，内置 HNSW 等多种索引算法",
    "向量数据库在大模型应用中扮演着长期记忆系统的角色",
]

# 批量生成嵌入向量（768 维）
vectors = model.encode(documents, normalize_embeddings=True)
# normalize_embeddings=True 确保所有向量长度为一，此时欧氏距离等价于余弦距离

# 创建向量数据库
db = VectorDatabase(dim=768, M=16, ef_search=50)
for i, (doc, vec) in enumerate(zip(documents, vectors)):
    db.insert(vec.tolist(), {"text": doc, "index": i})

# 语义搜索
queries = [
    "向量索引怎么加速相似度搜索",
    "大模型如何结合外部知识",
    "文本语义理解的技术方案"
]

for q in queries:
    q_vec = model.encode(q, normalize_embeddings=True)
    results = db.search(q_vec.tolist(), k=2)
    print(f"🔍 {q}")
    for r in results:
        dist_score = 1 - r['distance'] / 2  # 将欧氏距离转为相似度分数
        print(f"   [{dist_score:.2%}] {r['metadata']['text']}")
    print()


# === Block 11 (python) ===
# 模拟带有分类标签的数据
articles = [
    {"text": "HNSW 算法详解", "category": "算法", "date": "2026-01"},
    {"text": "Faiss 入门教程", "category": "工具", "date": "2026-02"},
    {"text": "RAG 技术实战", "category": "应用", "date": "2026-01"},
    {"text": "向量量化技术对比", "category": "算法", "date": "2026-03"},
    {"text": "Milvus 集群部署", "category": "工具", "date": "2026-02"},
]

article_vecs = model.encode([a["text"] for a in articles], normalize_embeddings=True)
db2 = VectorDatabase(dim=768, M=8, ef_search=20)

for article, vec in zip(articles, article_vecs):
    db2.insert(vec.tolist(), article)

# 只搜索 "算法" 分类的文章
query = "向量检索技术"
q_vec = model.encode(query, normalize_embeddings=True)

results = db2.search(q_vec.tolist(), k=5, 
                     filter_fn=lambda m: m.get("category") == "算法")
print(f"查询: {query}（限定: 算法分类）")
for r in results:
    print(f"  {r['metadata']['text']} | {r['metadata']['category']}")


# === Block 12 (python) ===
from openai import OpenAI
import numpy as np

class SimpleRAG:
    """一个基于向量数据库的最小 RAG 系统"""
    
    def __init__(self, db: VectorDatabase, embed_model, llm_client):
        self.db = db
        self.embed = embed_model
        self.llm = llm_client
    
    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """检索相关文档"""
        q_vec = self.embed.encode(query, normalize_embeddings=True)
        results = self.db.search(q_vec.tolist(), k=k)
        return [r["metadata"]["text"] for r in results]
    
    def generate(self, query: str, context: List[str]) -> str:
        """基于检索结果生成回答"""
        context_str = "\n\n".join(context)
        prompt = f"""基于以下参考信息回答问题。

参考信息：
{context_str}

问题：{query}

回答："""
        
        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3   # 低温度提高事实性
        )
        return response.choices[0].message.content
    
    def query(self, question: str) -> str:
        """检索→增强→生成 完整流程"""
        docs = self.retrieve(question)
        answer = self.generate(question, docs)
        return answer

# 使用示例
# client = OpenAI(api_key="your-key", base_url="...")
# rag = SimpleRAG(db, model, client)
# answer = rag.query("HNSW 如何加速向量搜索？")


# === Block 13 (python) ===
# 生产环境直接用 Faiss
import faiss

dim = 768
index = faiss.IndexHNSWFlat(dim, 32)  # M=32
index.hnsw.efConstruction = 200
index.hnsw.efSearch = 100

# 添加向量
index.add(np.array(vectors).astype(np.float32))

# 搜索
distances, indices = index.search(query.reshape(1, -1), k=10)


# === Block 14 (python) ===
class DeletableHNSW(HNSW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deleted = set()  # 已删除的节点 ID
    
    def delete(self, node_id: int):
        """标记删除（软删除）"""
        self.deleted.add(node_id)
        # 断开所有邻接关系
        for level in range(len(self.graphs)):
            if node_id < len(self.graphs[level]):
                for neighbor in self.graphs[level][node_id]:
                    self.graphs[level][neighbor].discard(node_id)
                self.graphs[level][node_id] = set()
    
    def search(self, query, k=10):
        results = super().search(query, k * 2)  # 多搜一些候选
        # 过滤已删除的
        valid = [(d, idx) for d, idx in results 
                 if idx not in self.deleted]
        return valid[:k]


# === Block 15 (python) ===
@dataclass
class FilteredSearch:
    """支持多字段复合过滤的搜索"""
    vector_db: VectorDatabase
    
    def search(self, query_vec, k=10, 
               categories=None, date_range=None, 
               tags=None):
        """复合过滤搜索"""
        def composite_filter(meta):
            if categories and meta.get("category") not in categories:
                return False
            if date_range:
                d = meta.get("date", "")
                if d < date_range[0] or d > date_range[1]:
                    return False
            if tags:
                meta_tags = set(meta.get("tags", []))
                if not meta_tags.intersection(set(tags)):
                    return False
            return True
        
        return self.vector_db.search(query_vec, k, filter_fn=composite_filter)


# === Block 16 (python) ===
# 多模态搜索场景
# 图像特征提取（使用 CLIP 等模型）
# text_features = model.encode_text("一只猫")
# image_features = model.encode_image(cat_image.jpg)
# db.insert(image_features, {"type": "image", "filename": "cat.jpg"})
# results = db.search(text_features)  # 用文本搜图像

