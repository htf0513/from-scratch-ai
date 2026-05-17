"""
手写 AI 知识图谱
From-scratch implementation
"""

# === Block 1 (python) ===
from __future__ import annotations
from typing import Dict, List, Set, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import json
import uuid


@dataclass
class Node:
    """图节点——代表一个实体"""
    id: str = field(default_factory=lambda: f"e_{uuid.uuid4().hex[:8]}")
    name: str = ""                  # 实体名称
    entity_type: str = "unknown"    # 实体类型（人物/地点/作品/...）
    properties: Dict[str, Any] = field(default_factory=dict)  # 属性字典

    def __repr__(self):
        return f"Node({self.name}, type={self.entity_type})"


@dataclass
class Edge:
    """图边——代表一个关系"""
    head_id: str           # 头实体 ID
    relation: str          # 关系名称
    tail_id: str           # 尾实体 ID
    weight: float = 1.0    # 关系权重（可选）
    properties: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self):
        return f"Edge({self.head_id} -[{self.relation}]-> {self.tail_id})"


# === Block 2 (python) ===
class GraphStore:
    """内存图存储引擎"""

    def __init__(self):
        self._nodes: Dict[str, Node] = {}           # id -> Node
        self._edges: Dict[str, List[Edge]] = {}      # head_id -> [Edge]
        # 索引：按关系类型组织的出边和入边
        self._out_edges_by_rel: Dict[str, List[Edge]] = defaultdict(list)
        self._in_edges_by_rel: Dict[str, List[Edge]] = defaultdict(list)
        # 名称索引
        self._name_index: Dict[str, str] = {}        # name -> node_id

    # ── 节点操作 ──

    def add_node(self, name: str, entity_type: str = "unknown",
                 properties: Optional[Dict] = None,
                 node_id: Optional[str] = None) -> Node:
        """添加一个节点（如果同名节点已存在，返回已有节点）"""
        if name in self._name_index:
            nid = self._name_index[name]
            # 合并属性
            if properties:
                self._nodes[nid].properties.update(properties)
            return self._nodes[nid]

        node = Node(
            id=node_id or f"e_{uuid.uuid4().hex[:8]}",
            name=name,
            entity_type=entity_type,
            properties=properties or {}
        )
        self._nodes[node.id] = node
        self._name_index[name] = node.id
        self._edges[node.id] = []
        return node

    def get_node(self, node_id: str) -> Optional[Node]:
        return self._nodes.get(node_id)

    def get_node_by_name(self, name: str) -> Optional[Node]:
        nid = self._name_index.get(name)
        return self._nodes.get(nid) if nid else None

    def remove_node(self, node_id: str) -> bool:
        if node_id not in self._nodes:
            return False
        # 删除所有涉及该节点的边
        node = self._nodes.pop(node_id)
        del self._edges[node_id]
        self._name_index.pop(node.name, None)
        # 从边的索引中清理
        self._out_edges_by_rel = defaultdict(list)
        self._in_edges_by_rel = defaultdict(list)
        # 重建索引（简化实现）
        self._rebuild_edge_indices()
        return True

    # ── 边操作 ──

    def add_edge(self, head_id: str, relation: str,
                 tail_id: str, weight: float = 1.0,
                 properties: Optional[Dict] = None) -> Edge:
        """添加一条有向边"""
        if head_id not in self._nodes or tail_id not in self._nodes:
            raise ValueError(f"节点不存在: {head_id} -> {tail_id}")

        edge = Edge(
            head_id=head_id, relation=relation,
            tail_id=tail_id, weight=weight,
            properties=properties or {}
        )
        self._edges[head_id].append(edge)
        self._out_edges_by_rel[relation].append(edge)
        # 也加入入边索引
        inv_rel = f"_inv_{relation}"
        inv_edge = Edge(
            head_id=tail_id, relation=inv_rel,
            tail_id=head_id, weight=weight
        )
        self._in_edges_by_rel[relation].append(inv_edge)
        return edge

    def get_out_edges(self, node_id: str,
                      relation: Optional[str] = None) -> List[Edge]:
        """获取节点的出边"""
        if node_id not in self._edges:
            return []
        if relation:
            return [e for e in self._edges[node_id] if e.relation == relation]
        return self._edges[node_id]

    def get_in_edges(self, node_id: str,
                     relation: Optional[str] = None) -> List[Edge]:
        """获取节点的入边"""
        edges = []
        for nid, edge_list in self._edges.items():
            for e in edge_list:
                if e.tail_id == node_id:
                    if relation is None or e.relation == relation:
                        edges.append(e)
        return edges

    def add_triple(self, head: str, relation: str, tail: str,
                   head_type: str = "unknown", tail_type: str = "unknown"):
        """便捷方法：添加三元组，自动创建不存在的实体节点"""
        h_node = self.add_node(head, head_type)
        t_node = self.add_node(tail, tail_type)
        return self.add_edge(h_node.id, relation, t_node.id)

    # ── 查询 ──

    def query(self, head: Optional[str] = None,
              relation: Optional[str] = None,
              tail: Optional[str] = None) -> List[Tuple[Node, Edge, Node]]:
        """灵活查询：支持任意组合的 head / relation / tail 过滤"""
        results = []
        for nid in self._nodes:
            for edge in self._edges[nid]:
                h = self._nodes[edge.head_id]
                t = self._nodes[edge.tail_id]
                if head and h.name != head:
                    continue
                if relation and edge.relation != relation:
                    continue
                if tail and t.name != tail:
                    continue
                results.append((h, edge, t))
        return results

    def _rebuild_edge_indices(self):
        """重建边索引"""
        self._out_edges_by_rel = defaultdict(list)
        self._in_edges_by_rel = defaultdict(list)
        for nid, edges in self._edges.items():
            for e in edges:
                self._out_edges_by_rel[e.relation].append(e)

    # ── 统计 ──

    def stats(self) -> Dict[str, int]:
        return {
            "nodes": len(self._nodes),
            "edges": sum(len(v) for v in self._edges.values()),
        }

    def __repr__(self):
        s = self.stats()
        return f"GraphStore({s['nodes']} nodes, {s['edges']} edges)"


# === Block 3 (python) ===
# 创建图
g = GraphStore()

# 添加三元组
g.add_triple("北京", "是首都", "中国", "城市", "国家")
g.add_triple("上海", "位于", "中国", "城市", "国家")
g.add_triple("北京", "人口", "2154万", "城市", "数量")

# 查询
results = g.query(tail="中国")
for h, e, t in results:
    print(f"  ({h.name}) -[{e.relation}]-> ({t.name})")

# 输出：
#   (北京) -[是首都]-> (中国)
#   (上海) -[位于]-> (中国)


# === Block 4 (python) ===
import re


class DictionaryNER:
    """基于词典的命名实体识别器"""

    def __init__(self):
        # 实体词典：type -> [实体名称列表]
        self._dictionary: Dict[str, Set[str]] = defaultdict(set)

    def add_entity(self, name: str, entity_type: str):
        """注册一个实体"""
        self._dictionary[entity_type].add(name.lower())

    def add_entities(self, entities: Dict[str, List[str]]):
        """批量注册实体"""
        for etype, names in entities.items():
            self._dictionary[etype].update(n.lower() for n in names)

    def recognize(self, text: str) -> List[Tuple[str, str, int, int]]:
        """
        识别文本中的实体
        返回: [(实体名称, 类型, 起始位置, 结束位置), ...]
        """
        text_lower = text.lower()
        results = []

        for etype, names in self._dictionary.items():
            for name in names:
                # 使用单词边界匹配，避免将 "北京" 匹配到 "北京市" 的内部
                pattern = r'\b' + re.escape(name) + r'\b'
                for match in re.finditer(pattern, text_lower):
                    start = match.start()
                    end = match.end()
                    # 恢复原始大小写
                    original = text[start:end]
                    results.append((original, etype, start, end))

        # 按出现位置排序，处理重叠实体（优先最长匹配）
        results.sort(key=lambda x: (x[2], -(x[3] - x[2])))
        return self._resolve_overlaps(results)

    @staticmethod
    def _resolve_overlaps(
        entities: List[Tuple[str, str, int, int]]
    ) -> List[Tuple[str, str, int, int]]:
        """解决重叠实体：优先保留更长的匹配"""
        if not entities:
            return []
        resolved = [entities[0]]
        for ent in entities[1:]:
            last = resolved[-1]
            # 如果与上一个实体重叠
            if ent[2] < last[3]:
                # 保留更长的那个
                if (ent[3] - ent[2]) > (last[3] - last[2]):
                    resolved[-1] = ent
            else:
                resolved.append(ent)
        return resolved


# 使用示例
ner = DictionaryNER()
ner.add_entities({
    "人物": ["刘慈欣", "鲁迅", "金庸"],
    "作品": ["三体", "三体 II：黑暗森林", "三体 III：死神永生",
             "狂人日记", "射雕英雄传"],
})

text = "刘慈欣创作了《三体》系列，其中《三体》获得了雨果奖。"
entities = ner.recognize(text)
for name, etype, start, end in entities:
    print(f"  实体: {name} | 类型: {etype} | 位置: {start}-{end}")

# 输出：
#   实体: 刘慈欣 | 类型: 人物 | 位置: 0-3
#   实体: 三体 | 类型: 作品 | 位置: 7-9
#   实体: 三体 | 类型: 作品 | 位置: 17-19


# === Block 5 (python) ===
class PatternRelationExtractor:
    """
    基于句法模式的简单关系抽取器
    通过预定义的语言模式匹配关系
    """

    def __init__(self):
        # 关系模式: relation -> [正则模式列表]
        # {关系名: [(模式正则, 头实体位置, 尾实体位置), ...]}
        # 位置: 1=head, 2=tail（相对模式中捕获组的顺序）
        self._patterns = {
            "创作": [
                (r'{head}创作(?:了)?{tail}', 1, 2),
                (r'{head}（?是{tail}的?作者', 1, 2),
                (r'{head}编写了{tail}', 1, 2),
            ],
            "属于": [
                (r'{head}是{tail}的?(?:一部分|组成部分)', 1, 2),
                (r'{head}属于{tail}', 1, 2),
                (r'{head}位于{tail}', 1, 2),
            ],
            "位于": [
                (r'{head}位于{tail}', 1, 2),
                (r'{head}在{tail}', 1, 2),
            ],
            "包含": [
                (r'{head}包含(?:了)?{tail}', 1, 2),
                (r'{head}包括{tail}', 1, 2),
            ],
        }

    def extract(self, text: str,
                entities: List[Tuple[str, str, int, int]]
                ) -> List[Tuple[str, str, str, float]]:
        """
        从文本中抽取关系三元组
        返回: [(头实体, 关系, 尾实体, 置信度), ...]
        """
        results = []

        # 遍历每一对实体
        for i, (h_name, h_type, h_start, h_end) in enumerate(entities):
            for j, (t_name, t_type, t_start, t_end) in enumerate(entities):
                if i == j:
                    continue

                # 提取头尾实体之间的文本片段作为上下文
                left = min(h_start, t_start)
                right = max(h_end, t_end)
                context = text[left:right]

                # 在上下文中尝试匹配关系模式
                for rel, patterns in self._patterns.items():
                    for pattern_template, head_pos, tail_pos in patterns:
                        # 将占位符替换为实体名称并编译正则
                        try:
                            p = pattern_template.format(
                                head=re.escape(h_name),
                                tail=re.escape(t_name)
                            )
                            if re.search(p, context):
                                results.append((h_name, rel, t_name, 0.8))
                        except re.error:
                            continue

        return results


# 使用示例
extractor = PatternRelationExtractor()
text = "刘慈欣创作了《三体》系列。《三体》获得了雨果奖。"

entities = ner.recognize(text)
triples = extractor.extract(text, entities)
for h, r, t, conf in triples:
    print(f"  ({h}) -[{r}]-> ({t})  [{conf:.1f}]")

# 输出：
#   (刘慈欣) -[创作]-> (三体)  [0.8]


# === Block 6 (python) ===
class KnowledgeExtractor:
    """完整的知识抽取管线"""

    def __init__(self, ner: DictionaryNER,
                 relation_extractor: PatternRelationExtractor):
        self.ner = ner
        self.relation_extractor = relation_extractor

    def extract_from_text(self, text: str) -> List[Tuple[str, str, str]]:
        """从单段文本中抽取所有三元组"""
        # 1. 命名实体识别
        entities = self.ner.recognize(text)

        # 2. 关系抽取
        triples_with_conf = self.relation_extractor.extract(text, entities)

        # 3. 过滤低置信度结果，返回三元组
        return [
            (h, r, t) for h, r, t, conf in triples_with_conf if conf > 0.5
        ]

    def extract_from_documents(
        self, documents: List[str]
    ) -> List[Tuple[str, str, str]]:
        """从多篇文档中批量抽取"""
        all_triples = set()
        for doc in documents:
            triples = self.extract_from_text(doc)
            all_triples.update(triples)
        return list(all_triples)


# === Block 7 (python) ===
# 准备词典
ner = DictionaryNER()
ner.add_entities({
    "人物": ["刘慈欣", "鲁迅", "金庸", "莫言", "余华"],
    "作品": ["三体", "三体II：黑暗森林", "三体III：死神永生",
             "狂人日记", "阿Q正传", "活着", "红高粱家族",
             "天龙八部", "射雕英雄传"],
    "奖项": ["雨果奖", "茅盾文学奖", "诺贝尔文学奖"],
    "地点": ["中国", "北京"],
})

# 准备关系抽取器
extractor = PatternRelationExtractor()

# 准备知识抽取管线
kg_extractor = KnowledgeExtractor(ner, extractor)

# 输入文档
documents = [
    "刘慈欣创作了《三体》系列科幻小说。",
    "《三体》获得了雨果奖最佳长篇小说奖。",
    "鲁迅创作了《狂人日记》和《阿Q正传》。",
    "余华写的小说《活着》获得了广泛好评。",
    "莫言是诺贝尔文学奖得主，他创作了《红高粱家族》。",
    "金庸编写了《天龙八部》和《射雕英雄传》。",
]

# 抽取知识
triples = kg_extractor.extract_from_documents(documents)
print("抽取到的三元组：")
for h, r, t in triples:
    print(f"  ({h}) -[{r}]-> ({t})")


# === Block 8 (python) ===
def populate_knowledge_graph(
    graph: GraphStore,
    triples: List[Tuple[str, str, str]]
) -> GraphStore:
    """将三元组批量导入图存储"""

    # 建立实体类型映射（简易版）
    entity_types = {
        "刘慈欣": "人物", "鲁迅": "人物", "金庸": "人物",
        "莫言": "人物", "余华": "人物",
        "三体": "作品", "狂人日记": "作品",
        "阿Q正传": "作品", "活着": "作品",
        "红高粱家族": "作品", "天龙八部": "作品",
        "射雕英雄传": "作品",
        "雨果奖": "奖项", "诺贝尔文学奖": "奖项",
        "北京": "地点", "中国": "地点",
    }

    for head, relation, tail in triples:
        h_type = entity_types.get(head, "unknown")
        t_type = entity_types.get(tail, "unknown")
        graph.add_triple(head, relation, tail, h_type, t_type)

    return graph


# 构建知识图谱
kg = GraphStore()
kg = populate_knowledge_graph(kg, triples)

print(f"知识图谱规模：{kg.stats()['nodes']} 个实体，{kg.stats()['edges']} 条关系")

# 查询：刘慈欣创作了哪些作品？
results = kg.query(head="刘慈欣", relation="创作")
print("\n刘慈欣的作品：")
for h, e, t in results:
    print(f"  → {t.name}")

# 查询：谁创作了三体？
results = kg.query(tail="三体", relation="创作")
print("\n三体的创作者：")
for h, e, t in results:
    print(f"  → {h.name}")


# === Block 9 (python) ===
class RuleReasoner:
    """
    基于规则的推理引擎
    支持传递性推理、对称性推理、组合推理等
    """

    def __init__(self, graph: GraphStore):
        self.graph = graph

    def transitive_closure(self, relation: str,
                           max_depth: int = 3) -> List[Tuple[str, str, str]]:
        """
        传递闭包推理
        如果 A -[relation]-> B 且 B -[relation]-> C，则 A -[relation]-> C
        """
        inferred = []

        # 获取所有该关系类型的边
        all_edges = []
        for nid in self.graph._nodes:
            for e in self.graph._edges[nid]:
                if e.relation == relation:
                    all_edges.append(e)

        # 构建邻接表
        adj = defaultdict(list)
        for e in all_edges:
            adj[e.head_id].append(e.tail_id)

        # BFS 遍历每个节点
        for start_id in adj:
            visited = set()
            queue = [(start_id, 0)]

            while queue:
                current, depth = queue.pop(0)
                if depth >= max_depth:
                    continue
                for neighbor in adj.get(current, []):
                    if neighbor == start_id:
                        continue
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, depth + 1))
                        h = self.graph.get_node(start_id)
                        t = self.graph.get_node(neighbor)
                        if h and t:
                            inferred.append((h.name, relation, t.name))

        return inferred

    def symmetric_closure(self, relation: str,
                          symmetric_relation: str) -> List[Tuple[str, str, str]]:
        """
        对称推理
        如果 A -[relation]-> B，则 B -[symmetric_relation]-> A
        适用于：夫妻、兄弟、相邻等对称关系
        """
        inferred = []
        results = self.graph.query(relation=relation)
        for h, e, t in results:
            # 检查反向关系是否已存在
            existing = self.graph.query(
                head=t.name, relation=symmetric_relation, tail=h.name
            )
            if not existing:
                inferred.append((t.name, symmetric_relation, h.name))
        return inferred

    def composite_reasoning(
        self,
        rule: Tuple[str, str, str, str]
    ) -> List[Tuple[str, str, str]]:
        """
        组合推理
        规则: (rel1, rel2, rel3) 表示如果 A-rel1->B 且 B-rel2->C，则 A-rel3->C
        """
        rel1, rel2, rel3 = rule
        inferred = []

        for nid in self.graph._nodes:
            # 查找 A-rel1->B
            for e1 in self.graph.get_out_edges(nid, relation=rel1):
                b_id = e1.tail_id
                # 查找 B-rel2->C
                for e2 in self.graph.get_out_edges(b_id, relation=rel2):
                    c_id = e2.tail_id
                    h = self.graph.get_node(nid)
                    t = self.graph.get_node(c_id)
                    if h and t:
                        # 检查 rel3 是否已存在
                        existing = self.graph.query(
                            head=h.name, relation=rel3, tail=t.name
                        )
                        if not existing:
                            inferred.append((h.name, rel3, t.name))

        return inferred


# === Block 10 (python) ===
# 先在图中补充一些地理位置数据
kg.add_triple("北京", "位于", "华北地区", "城市", "区域")
kg.add_triple("华北地区", "位于", "中国", "区域", "国家")
kg.add_triple("上海", "位于", "华东地区", "城市", "区域")
kg.add_triple("华东地区", "位于", "中国", "区域", "国家")

# 初始化推理引擎
reasoner = RuleReasoner(kg)

# 传递性推理：北京 -> 华北地区 -> 中国
transitive = reasoner.transitive_closure("位于")
print("传递性推理结果（位于关系）：")
for h, r, t in transitive:
    print(f"  ({h}) -[{r}]-> ({t})")

# 输出：
#   (北京) -[位于]-> (中国)
#   (上海) -[位于]-> (中国)

# 组合推理：如果 X 创作了 Y 且 Y 获得了 Z，则 X 与 Z 有关
# 规则: (创作, 获得, 相关)
kg.add_triple("三体", "获得", "雨果奖", "作品", "奖项")
kg.add_triple("活着", "获得", "茅盾文学奖", "作品", "奖项")

composite = reasoner.composite_reasoning(("创作", "获得", "相关"))
print("\n组合推理结果：")
for h, r, t in composite:
    print(f"  ({h}) -[{r}]-> ({t})")

# 输出：
#   (刘慈欣) -[相关]-> (雨果奖)


# === Block 11 (python) ===
@dataclass
class InferredTriple:
    head: str
    relation: str
    tail: str
    confidence: float     # 置信度 0-1
    rule_name: str        # 使用的推理规则

class ConfidenceReasoner(RuleReasoner):
    """带置信度的推理引擎"""

    def transitive_closure(self, relation: str,
                           max_depth: int = 3) -> List[InferredTriple]:
        base = super().transitive_closure(relation, max_depth)
        return [
            InferredTriple(h, r, t,
                           confidence=0.7 ** self._calc_distance(h, r, t),
                           rule_name="transitive_closure")
            for h, r, t in base
        ]

    def _calc_distance(self, head, relation, tail) -> int:
        """计算推理路径长度"""
        results = self.graph.query(head=head, relation=relation)
        visited = {head}
        queue = [(tail, 1)]
        while queue:
            current, dist = queue.pop(0)
            for h, e, t in self.graph.query(head=current, relation=relation):
                if t.name == tail:
                    return dist
                if t.name not in visited:
                    visited.add(t.name)
                    queue.append((t.name, dist + 1))
        return 3  # 默认


# === Block 12 (python) ===
class KnowledgeGraphQuery:
    """知识图谱查询封装"""

    def __init__(self, graph: GraphStore):
        self.graph = graph

    def find_path(self, start_name: str, end_name: str,
                  max_depth: int = 4) -> List[List[Tuple[str, str, str]]]:
        """
        查找两个实体之间的路径（BFS）
        返回: [[(实体A, 关系, 实体B), ...], ...]
        """
        start_id = self.graph._name_index.get(start_name)
        end_id = self.graph._name_index.get(end_name)

        if not start_id or not end_id:
            return []

        # BFS
        queue = [(start_id, [])]
        visited = {start_id}
        paths = []

        while queue:
            current, path = queue.pop(0)
            if current == end_id:
                paths.append(path)
                continue

            if len(path) >= max_depth:
                continue

            for edge in self.graph.get_out_edges(current):
                if edge.tail_id not in visited or edge.tail_id == end_id:
                    visited.add(edge.tail_id)
                    h = self.graph.get_node(edge.head_id)
                    t = self.graph.get_node(edge.tail_id)
                    new_path = path + [(h.name, edge.relation, t.name)]
                    queue.append((edge.tail_id, new_path))

        return paths

    def nearest_neighbors(self, entity_name: str,
                          max_depth: int = 2) -> Dict[str, Set[str]]:
        """获取实体的邻域（跳邻实体集合）"""
        entity_id = self.graph._name_index.get(entity_name)
        if not entity_id:
            return {}

        neighbors = defaultdict(set)
        visited = {entity_id}
        queue = [(entity_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if depth >= max_depth:
                continue

            for edge in self.graph.get_out_edges(current):
                t = self.graph.get_node(edge.tail_id)
                if t and edge.tail_id not in visited:
                    visited.add(edge.tail_id)
                    neighbors[depth + 1].add(t.name)
                    queue.append((edge.tail_id, depth + 1))

            for edge in self.graph.get_in_edges(current):
                h = self.graph.get_node(edge.head_id)
                if h and edge.head_id not in visited:
                    visited.add(edge.head_id)
                    neighbors[depth + 1].add(h.name)

        return dict(neighbors)


# 查询示例
q = KnowledgeGraphQuery(kg)

# 查询刘慈欣到雨果奖的路径
paths = q.find_path("刘慈欣", "雨果奖")
print("刘慈欣 → 雨果奖 的路径：")
for path in paths:
    print("  " + " → ".join(
        [f"({step[0]}) -[{step[1]}]-> ({step[2]})" for step in path]
    ))

# 输出：
#   刘慈欣 → 雨果奖 的路径：
#     (刘慈欣) -[创作]-> (三体) → (三体) -[获得]-> (雨果奖)


# === Block 13 (python) ===
class GraphPersistence:
    """图持久化工具"""

    @staticmethod
    def to_json(graph: GraphStore) -> str:
        """将图序列化为 JSON"""
        data = {
            "nodes": {
                nid: {
                    "name": node.name,
                    "type": node.entity_type,
                    "properties": node.properties,
                }
                for nid, node in graph._nodes.items()
            },
            "edges": [
                {
                    "head_id": edge.head_id,
                    "relation": edge.relation,
                    "tail_id": edge.tail_id,
                    "weight": edge.weight,
                    "properties": edge.properties,
                }
                for edges in graph._edges.values()
                for edge in edges
            ],
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(json_str: str) -> GraphStore:
        """从 JSON 恢复图"""
        data = json.loads(json_str)
        graph = GraphStore()

        # 恢复节点
        for nid, node_data in data["nodes"].items():
            graph._nodes[nid] = Node(
                id=nid,
                name=node_data["name"],
                entity_type=node_data["type"],
                properties=node_data["properties"],
            )
            graph._name_index[node_data["name"]] = nid
            graph._edges[nid] = []

        # 恢复边
        for edge_data in data["edges"]:
            edge = Edge(
                head_id=edge_data["head_id"],
                relation=edge_data["relation"],
                tail_id=edge_data["tail_id"],
                weight=edge_data.get("weight", 1.0),
                properties=edge_data.get("properties", {}),
            )
            graph._edges[edge.head_id].append(edge)
            graph._out_edges_by_rel[edge.relation].append(edge)

        return graph

    @staticmethod
    def save(graph: GraphStore, filepath: str):
        """保存到文件"""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(GraphPersistence.to_json(graph))

    @staticmethod
    def load(filepath: str) -> GraphStore:
        """从文件加载"""
        with open(filepath, "r", encoding="utf-8") as f:
            return GraphPersistence.from_json(f.read())


# === Block 14 (python) ===
def build_complete_kg():
    """完整的知识图谱构建流程"""
    print("=" * 60)
    print(" 🤖 从零构建 AI 知识图谱")
    print("=" * 60)

    # Step 1: 准备 NLP 工具
    print("\n[1/5] 初始化 NER 和关系抽取器...")
    ner = DictionaryNER()
    ner.add_entities({
        "人物": ["刘慈欣", "鲁迅", "金庸", "莫言", "余华", "马云"],
        "作品": ["三体", "狂人日记", "阿Q正传", "活着",
                 "红高粱家族", "天龙八部", "射雕英雄传",
                 "阿里巴巴", "淘宝"],
        "奖项": ["雨果奖", "茅盾文学奖", "诺贝尔文学奖"],
        "地点": ["北京", "上海", "杭州", "中国", "美国"],
        "公司": ["阿里巴巴", "腾讯"],
    })

    re_extractor = PatternRelationExtractor()

    # Step 2: 知识抽取
    print("[2/5] 从文档中抽取知识...")
    extractor = KnowledgeExtractor(ner, re_extractor)
    documents = [
        "刘慈欣创作了《三体》系列。三体获得了雨果奖。",
        "鲁迅创作了《狂人日记》和《阿Q正传》。",
        "余华创作了《活着》。活着获得了广泛好评。",
        "莫言创作了《红高粱家族》，获得了诺贝尔文学奖。",
        "金庸创作了《天龙八部》和《射雕英雄传》。",
        "马云创立了阿里巴巴，总部在杭州。",
        "北京是中国的首都。上海位于中国。",
    ]
    triples = extractor.extract_from_documents(documents)
    print(f"    抽取到 {len(triples)} 条三元组")

    # Step 3: 导入图存储
    print("[3/5] 构建图存储...")
    kg = GraphStore()
    entity_types = {
        "刘慈欣": "人物", "鲁迅": "人物", "金庸": "人物",
        "莫言": "人物", "余华": "人物", "马云": "人物",
        "三体": "作品", "狂人日记": "作品", "阿Q正传": "作品",
        "活着": "作品", "红高粱家族": "作品", "天龙八部": "作品",
        "射雕英雄传": "作品", "阿里巴巴": "公司", "淘宝": "作品",
        "雨果奖": "奖项", "茅盾文学奖": "奖项", "诺贝尔文学奖": "奖项",
        "北京": "地点", "上海": "地点", "杭州": "地点",
        "中国": "国家", "美国": "国家",
    }
    for head, rel, tail in triples:
        kg.add_triple(head, rel, tail,
                      entity_types.get(head, "unknown"),
                      entity_types.get(tail, "unknown"))

    # 补充手工标注的三元组
    kg.add_triple("北京", "是首都", "中国", "地点", "国家")
    kg.add_triple("上海", "位于", "中国", "地点", "国家")
    kg.add_triple("杭州", "位于", "中国", "地点", "国家")
    kg.add_triple("马云", "创立", "阿里巴巴", "人物", "公司")
    kg.add_triple("三体", "获得", "雨果奖", "作品", "奖项")
    kg.add_triple("红高粱家族", "获得", "诺贝尔文学奖", "作品", "奖项")

    print(f"    图状态：{kg.stats()['nodes']} 节点, {kg.stats()['edges']} 边")

    # Step 4: 推理
    print("[4/5] 执行推理...")
    reasoner = ConfidenceReasoner(kg)
    inferred = reasoner.transitive_closure("位于")
    print(f"    传递推理（位于）：发现 {len(inferred)} 条隐含关系")

    # 组合推理：创作 + 获得 → 相关
    composite = reasoner.composite_reasoning(("创作", "获得", "相关"))
    print(f"    组合推理（创作+获得→相关）：发现 {len(composite)} 条隐含关系")

    # Step 5: 查询与可视化
    print("\n[5/5] 查询示例：")
    q = KnowledgeGraphQuery(kg)

    # 查询路径
    paths = q.find_path("刘慈欣", "雨果奖")
    print(f"  📍 刘慈欣 → 雨果奖:")
    for path in paths:
        chain = " → ".join(f"{s[0]} -[{s[1]}]-> {s[2]}" for s in path)
        print(f"    {chain}")

    paths = q.find_path("莫言", "诺贝尔文学奖")
    print(f"  📍 莫言 → 诺贝尔文学奖:")
    for path in paths:
        chain = " → ".join(f"{s[0]} -[{s[1]}]-> {s[2]}" for s in path)
        print(f"    {chain}")

    # 实体邻域
    neighbors = q.nearest_neighbors("鲁迅", max_depth=1)
    print(f"  📍 鲁迅的1跳邻居: {neighbors.get(1, set())}")

    return kg


if __name__ == "__main__":
    kg = build_complete_kg()

    # 持久化
    GraphPersistence.save(kg, "knowledge_graph.json")
    print("\n✅ 知识图谱已保存到 knowledge_graph.json")

    # 加载验证
    kg_loaded = GraphPersistence.load("knowledge_graph.json")
    print(f"✅ 加载验证：{kg_loaded.stats()['nodes']} 节点, "
          f"{kg_loaded.stats()['edges']} 边")

