from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np
import torch
from torch import FloatTensor, LongTensor


class IVectorIndex(ABC):
    """
    Base interface for vector index backends used for nearest-neighbor search.
    Built once from gallery embeddings, queried repeatedly for each new batch of queries.
    All implementations return L2 distances and gallery indices sorted ascending.
    """

    @abstractmethod
    def add(self, embeddings: FloatTensor) -> None:
        """
        Index the gallery embeddings.

        Args:
            embeddings: Gallery embeddings with the shape [n_gallery, emb_dim].
        """
        raise NotImplementedError

    @abstractmethod
    def search(self, embeddings: FloatTensor, top_n: int) -> Tuple[FloatTensor, LongTensor]:
        """
        Find the top_n nearest gallery items for each query embedding.

        Args:
            embeddings: Query embeddings with the shape [n_query, emb_dim].
            top_n: Number of nearest neighbors to retrieve per query.

        Returns:
            distances: FloatTensor [n_query, top_n] — L2 distances, sorted ascending.
            indices:   LongTensor  [n_query, top_n] — gallery indices.
        """
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class SklearnKNNIndex(IVectorIndex):
    """
    Exact nearest-neighbor search backed by sklearn.neighbors.NearestNeighbors.
    Suitable for small-to-medium galleries. No extra dependencies beyond scikit-learn.

    Args:
        embeddings: Gallery embeddings [n_gallery, emb_dim]. Calls add() automatically if provided.
    """

    def __init__(self, embeddings: FloatTensor = None):
        from sklearn.neighbors import NearestNeighbors
        self._nn = NearestNeighbors(metric="euclidean", algorithm="auto")
        self._n = 0
        if embeddings is not None:
            self.add(embeddings)

    def add(self, embeddings: FloatTensor) -> None:
        vectors = embeddings.detach().cpu().numpy()
        self._nn.fit(vectors)
        self._n = len(vectors)

    def search(self, embeddings: FloatTensor, top_n: int) -> Tuple[FloatTensor, LongTensor]:
        top_n = min(top_n, self._n)
        vectors = embeddings.detach().cpu().numpy()
        distances_np, indices_np = self._nn.kneighbors(vectors, n_neighbors=top_n)
        return (
            torch.from_numpy(distances_np.astype(np.float32)),
            torch.from_numpy(indices_np.astype(np.int64)),
        )

    def __len__(self) -> int:
        return self._n


class FaissIndex(IVectorIndex):
    """
    Nearest-neighbor search backed by FAISS (https://github.com/facebookresearch/faiss).
    Uses IndexFlatL2 (exact) by default. Pass a custom faiss_index for IVF/HNSW/etc.

    Args:
        embeddings: Gallery embeddings [n_gallery, emb_dim]. Calls add() automatically if provided.
        faiss_index: Pre-configured FAISS index. When None, IndexFlatL2 is created automatically.
    """

    def __init__(self, embeddings: FloatTensor = None, faiss_index=None):
        self._index = faiss_index
        self._n = 0
        if embeddings is not None:
            self.add(embeddings)

    def add(self, embeddings: FloatTensor) -> None:
        import faiss
        vectors = embeddings.detach().cpu().numpy().astype(np.float32)
        if self._index is None:
            self._index = faiss.IndexFlatL2(vectors.shape[1])
        self._index.add(vectors)
        self._n = self._index.ntotal

    def search(self, embeddings: FloatTensor, top_n: int) -> Tuple[FloatTensor, LongTensor]:
        top_n = min(top_n, self._n)
        vectors = embeddings.detach().cpu().numpy().astype(np.float32)
        distances_np, indices_np = self._index.search(vectors, top_n)
        # FAISS trả về squared L2, convert về L2 để nhất quán với sklearn
        distances = torch.from_numpy(distances_np.astype(np.float32)).sqrt()
        indices = torch.from_numpy(indices_np.astype(np.int64))
        return distances, indices

    def __len__(self) -> int:
        return self._n


class QdrantIndex(IVectorIndex):
    """
    Nearest-neighbor search backed by Qdrant (https://qdrant.tech).
    Dùng in-memory collection, không cần Qdrant server riêng.

    Args:
        embeddings: Gallery embeddings [n_gallery, emb_dim]. Calls add() automatically if provided.
        collection_name: Tên Qdrant collection.
        batch_size: Số points upload mỗi batch.
    """

    def __init__(
        self,
        embeddings: FloatTensor = None,
        collection_name: str = "oml_gallery",
        batch_size: int = 256,
    ):
        from qdrant_client import QdrantClient
        self._client = QdrantClient(":memory:")
        self._collection = collection_name
        self._batch_size = batch_size
        self._n = 0
        if embeddings is not None:
            self.add(embeddings)

    def add(self, embeddings: FloatTensor) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams
        vectors = embeddings.detach().cpu().numpy().astype(np.float32)
        self._n = len(vectors)
        self._client.recreate_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.EUCLID),
        )
        points = [PointStruct(id=i, vector=vectors[i].tolist()) for i in range(self._n)]
        for start in range(0, self._n, self._batch_size):
            self._client.upsert(
                collection_name=self._collection,
                points=points[start: start + self._batch_size],
            )

    def search(self, embeddings: FloatTensor, top_n: int) -> Tuple[FloatTensor, LongTensor]:
        top_n = min(top_n, self._n)
        vectors = embeddings.detach().cpu().numpy().astype(np.float32)
        all_distances, all_indices = [], []
        for vec in vectors:
            response = self._client.query_points(
                collection_name=self._collection,
                query=vec.tolist(),
                limit=top_n,
            )
            all_distances.append([r.score for r in response.points])
            all_indices.append([r.id for r in response.points])
        return (
            torch.tensor(all_distances, dtype=torch.float32),
            torch.tensor(all_indices, dtype=torch.int64),
        )

    def __len__(self) -> int:
        return self._n


__all__ = ["IVectorIndex", "SklearnKNNIndex", "FaissIndex", "QdrantIndex"]
