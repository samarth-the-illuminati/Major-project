import torch
import torch.nn as nn

from contextual_gate_summarizer import ContextualGateLayer


class GlobalAttentionLayer(nn.Module):
    """
    Lightweight self-attention applied across chunk-level pooled
    representations only (typically 5-15 chunks for a long document),
    never across individual sentences. This is what makes it cheap:
    attention cost scales with the number of CHUNKS, not the number
    of sentences.
    """

    def __init__(self, hidden_dim: int = 128, num_heads: int = 2):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, chunk_vectors: torch.Tensor) -> torch.Tensor:
        attention_output, _ = self.attention(
            chunk_vectors,
            chunk_vectors,
            chunk_vectors,
        )

        return self.norm(chunk_vectors + attention_output)


class HierarchicalGateRanker(nn.Module):
    """
    Two-stage ranker designed to fix the specific failure mode found
    in the Option A experiment: the plain ContextualGateLayer degrades
    even within its trained sequence length, suggesting the single
    global hidden state is the bottleneck, not just unfamiliarity with
    long sequences.

    Stage 1 (local): the document is split into fixed-size chunks.
    ContextualGateLayer runs WITHIN each chunk only — it never has to
    carry state across more than `chunk_size` sentences, directly
    bounding the sequence length any single recurrent pass is
    responsible for.

    Stage 2 (global): each chunk is pooled to one vector, and a small
    self-attention layer lets chunks exchange information with each
    other. Attention has no distance-based dilution the way a single
    recurrent state does, so this is the mechanism responsible for
    long-range relevance.

    The two are combined by broadcasting each chunk's global-context
    vector back to every sentence inside that chunk before scoring.
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 128,
        chunk_size: int = 25,
        num_heads: int = 2,
    ):
        super().__init__()

        self.chunk_size = chunk_size

        self.local_gate = ContextualGateLayer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
        )

        self.global_attention = GlobalAttentionLayer(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
        )

        self.combine_projection = nn.Linear(hidden_dim * 2, hidden_dim)

        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        # embeddings: [batch_size=1, sequence_length, input_dim]
        batch_size, sequence_length, _ = embeddings.shape

        local_chunk_outputs = []
        pooled_chunk_vectors = []

        for start in range(0, sequence_length, self.chunk_size):
            end = min(start + self.chunk_size, sequence_length)
            chunk_embeddings = embeddings[:, start:end, :]

            chunk_local_output = self.local_gate(chunk_embeddings)
            local_chunk_outputs.append(chunk_local_output)

            pooled_chunk_vectors.append(
                chunk_local_output.mean(dim=1, keepdim=True)
            )

        chunk_vectors = torch.cat(pooled_chunk_vectors, dim=1)
        global_chunk_context = self.global_attention(chunk_vectors)

        combined_outputs = []

        for chunk_index, local_output in enumerate(local_chunk_outputs):
            chunk_length = local_output.shape[1]

            global_vector_for_chunk = global_chunk_context[
                :, chunk_index : chunk_index + 1, :
            ].expand(-1, chunk_length, -1)

            combined = torch.cat(
                [local_output, global_vector_for_chunk],
                dim=-1,
            )

            combined = torch.tanh(self.combine_projection(combined))
            combined_outputs.append(combined)

        full_sequence_representation = torch.cat(combined_outputs, dim=1)

        raw_scores = self.scorer(full_sequence_representation).squeeze(-1)

        return raw_scores
