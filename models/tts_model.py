"""
Refined Tacotron-ish TTS acoustic model (minimal but correct fixes):
- Prenet output dim is not hardcoded (robust to config changes)
- Stop labels support mel_lengths (handles padding correctly)
- Inference stops per sample independently and pads remaining frames
- Includes a masked loss function (mel + stop)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Encoder
# -------------------------
class Encoder(nn.Module):
    """Text encoder: token ids -> encoder states."""
    def __init__(self, vocab_size, hidden_dim, num_layers=2, pad_id=0, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, text_ids):
        """
        text_ids: (B, T_text)
        returns:
          enc: (B, T_text, H)
          text_mask: (B, T_text) bool (True for non-pad)
        """
        text_mask = (text_ids != self.pad_id)
        x = self.embedding(text_ids)  # (B,T,H)
        x, _ = self.lstm(x)           # (B,T,2H)
        x = self.proj(x)              # (B,T,H)
        return x, text_mask


# -------------------------
# Attention
# -------------------------
class Attention(nn.Module):
    """Scaled dot-product attention."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, query, key, value, key_mask=None):
        """
        query: (B, T_q, H)
        key/value: (B, T_k, H)
        key_mask: (B, T_k) bool True=valid
        """
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B,T_q,T_k)
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.unsqueeze(1), -1e9)

        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, V)  # (B,T_q,H)
        return ctx, attn


# -------------------------
# Prenet
# -------------------------
class Prenet(nn.Module):
    """Tacotron-style prenet (dropout applied even in inference)."""
    def __init__(self, in_dim, sizes=(256, 128), dropout=0.5):
        super().__init__()
        assert len(sizes) > 0
        self.out_dim = sizes[-1]
        self.dropout = dropout

        layers = []
        prev = in_dim
        for s in sizes:
            layers.append(nn.Linear(prev, s))
            layers.append(nn.ReLU())
            prev = s
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        y = self.net(x)
        # apply dropout always (as in Tacotron)
        y = F.dropout(y, p=self.dropout, training=True)
        return y


# -------------------------
# Decoder
# -------------------------
class Decoder(nn.Module):
    """AR LSTM + attention + stop gate."""
    def __init__(
        self,
        hidden_dim,
        num_mels,
        num_layers=2,
        prenet_sizes=(256, 128),
        prenet_dropout=0.5,
        rnn_dropout=0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_mels = num_mels

        self.prenet = Prenet(num_mels, sizes=prenet_sizes, dropout=prenet_dropout)
        self.attention = Attention(hidden_dim)

        self.rnn = nn.LSTM(
            input_size=self.prenet.out_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        # IMPORTANT: use attention context in outputs
        self.mel_proj = nn.Linear(hidden_dim + hidden_dim, num_mels)
        self.stop_proj = nn.Linear(hidden_dim + hidden_dim, 1)

    def forward(self, enc_out, enc_mask=None, target_mels=None, teacher_forcing=True):
        """
        Training forward.
        enc_out: (B, T_text, H)
        target_mels: (B, T_mel, M) optional
        Returns:
          mel_out: (B, T_out, M)
          stop_logits: (B, T_out)
          attns: list of attention maps (B,1,T_text) each step
        """
        B, T_text, _ = enc_out.shape
        device = enc_out.device

        if target_mels is not None:
            T_out = target_mels.size(1)
        else:
            T_out = max(200, int(T_text * 6))

        prev_mel = torch.zeros(B, 1, self.num_mels, device=device)
        prev_ctx = torch.zeros(B, 1, self.hidden_dim, device=device)
        h = None

        mels, stops, attns = [], [], []

        for t in range(T_out):
            pm = self.prenet(prev_mel)                 # (B,1,P)
            rnn_in = torch.cat([pm, prev_ctx], dim=-1) # (B,1,P+H)
            dec_out, h = self.rnn(rnn_in, h)           # (B,1,H)

            ctx, attn = self.attention(dec_out, enc_out, enc_out, key_mask=enc_mask)  # (B,1,H)

            feat = torch.cat([dec_out, ctx], dim=-1)   # (B,1,2H)
            mel = self.mel_proj(feat)                  # (B,1,M)
            stop_logit = self.stop_proj(feat).squeeze(-1)  # (B,1)

            mels.append(mel)
            stops.append(stop_logit)
            attns.append(attn)

            # teacher forcing: feed ground-truth frame t as next prev_mel
            if teacher_forcing and target_mels is not None:
                prev_mel = target_mels[:, t:t+1, :]
            else:
                prev_mel = mel

            prev_ctx = ctx

        mel_out = torch.cat(mels, dim=1)                  # (B,T,M)
        stop_logits = torch.cat(stops, dim=1).squeeze(-1) # (B,T)
        return mel_out, stop_logits, attns

    @torch.no_grad()
    def infer(
        self,
        enc_out,
        enc_mask=None,
        max_len=None,
        stop_threshold=0.5,
        min_len=20,
    ):
        """
        Inference without teacher forcing.
        Stops each sample independently; pads remainder with last mel (or zeros).
        Returns:
          mel: (B, T, M)
          stop_probs: (B, T)
        """
        B, T_text, _ = enc_out.shape
        device = enc_out.device

        if max_len is None:
            max_len = max(200, int(T_text * 6))

        prev_mel = torch.zeros(B, 1, self.num_mels, device=device)
        prev_ctx = torch.zeros(B, 1, self.hidden_dim, device=device)
        h = None

        finished = torch.zeros(B, device=device, dtype=torch.bool)

        mels = []
        stop_probs = []

        for t in range(max_len):
            pm = self.prenet(prev_mel)
            rnn_in = torch.cat([pm, prev_ctx], dim=-1)
            dec_out, h = self.rnn(rnn_in, h)

            ctx, _ = self.attention(dec_out, enc_out, enc_out, key_mask=enc_mask)
            feat = torch.cat([dec_out, ctx], dim=-1)

            mel = self.mel_proj(feat)  # (B,1,M)
            stop_logit = self.stop_proj(feat).squeeze(-1)  # (B,1)
            prob = torch.sigmoid(stop_logit).squeeze(1)    # (B,)

            # Decide newly finished (after min_len)
            if t >= min_len:
                newly_finished = (prob > stop_threshold) & (~finished)
                finished = finished | newly_finished

            # For finished samples, keep mel stable (or zero). Here: keep last mel.
            if mels:
                last_mel = mels[-1]  # (B,1,M)
                mel = torch.where(finished.view(B, 1, 1), last_mel, mel)

            mels.append(mel)
            stop_probs.append(prob.unsqueeze(1))  # (B,1)

            prev_mel = mel
            prev_ctx = ctx

            if torch.all(finished) and t >= min_len:
                break

        mel_out = torch.cat(mels, dim=1)              # (B,T,M)
        stop_out = torch.cat(stop_probs, dim=1)       # (B,T)
        return mel_out, stop_out


# -------------------------
# PostNet
# -------------------------
class PostNet(nn.Module):
    """PostNet residual refinement."""
    def __init__(self, num_mels, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        self.convs.append(nn.Conv1d(num_mels, hidden_dim, 5, padding=2))
        for _ in range(3):
            self.convs.append(nn.Conv1d(hidden_dim, hidden_dim, 5, padding=2))
        self.convs.append(nn.Conv1d(hidden_dim, num_mels, 5, padding=2))

        for _ in range(4):
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = dropout

    def forward(self, mel):
        x = mel.transpose(1, 2)  # (B,M,T)

        for i in range(4):
            x = self.convs[i](x)
            x = self.bns[i](x)
            x = torch.tanh(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x)
        return x.transpose(1, 2)  # (B,T,M)


# -------------------------
# Full model
# -------------------------
class TTSModel(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, num_mels=80, pad_id=0):
        super().__init__()
        self.encoder = Encoder(vocab_size, hidden_dim, pad_id=pad_id)
        self.decoder = Decoder(hidden_dim, num_mels)
        self.postnet = PostNet(num_mels)

    def forward(self, text_ids, mels=None, teacher_forcing=True):
        enc_out, enc_mask = self.encoder(text_ids)
        mel_pred, stop_logits, attns = self.decoder(
            enc_out, enc_mask=enc_mask, target_mels=mels, teacher_forcing=teacher_forcing
        )
        mel_refined = mel_pred + self.postnet(mel_pred)
        return mel_pred, mel_refined

    @torch.no_grad()
    def infer(self, text_ids, max_len=None, stop_threshold=0.5, min_len=20, use_postnet=True):
        enc_out, enc_mask = self.encoder(text_ids)
        mel, stop_probs = self.decoder.infer(
            enc_out, enc_mask=enc_mask, max_len=max_len,
            stop_threshold=stop_threshold, min_len=min_len
        )
        if use_postnet:
            mel = mel + self.postnet(mel)
        return mel, stop_probs


# -------------------------
# Masking + Stop labels + Loss
# -------------------------
def make_mel_mask(mel_lengths, max_len=None):
    """
    mel_lengths: (B,) long/int
    returns mask: (B, T) bool True=valid
    """
    B = mel_lengths.size(0)
    T = int(mel_lengths.max().item()) if max_len is None else int(max_len)
    idx = torch.arange(T, device=mel_lengths.device).unsqueeze(0)  # (1,T)
    return idx < mel_lengths.unsqueeze(1)  # (B,T)


def make_stop_labels(mel_lengths, max_len):
    """
    Stop label = 1 at last valid frame, else 0.
    Returns: (B, T) float
    """
    B = mel_lengths.size(0)
    labels = torch.zeros(B, max_len, device=mel_lengths.device)
    last = torch.clamp(mel_lengths - 1, min=0, max=max_len - 1)
    labels[torch.arange(B, device=mel_lengths.device), last] = 1.0
    return labels


def masked_l1(pred, target, mask_bt):
    """
    pred/target: (B,T,M)
    mask_bt: (B,T) bool
    """
    mask = mask_bt.unsqueeze(-1).float()
    loss = (pred - target).abs() * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom


def tts_loss(
    mel_pred,
    mel_refined,
    stop_logits,
    mel_target,
    mel_lengths,
    w_mel=1.0,
    w_refined=1.0,
    w_stop=0.5,
):
    """
    mel_pred/mel_refined: (B,T,M)
    stop_logits: (B,T)
    mel_target: (B,T,M) (padded)
    mel_lengths: (B,) real lengths (no. of valid frames)
    """
    B, T, _ = mel_target.shape
    mel_mask = make_mel_mask(mel_lengths, max_len=T)  # (B,T)

    mel_loss = masked_l1(mel_pred, mel_target, mel_mask)
    refined_loss = masked_l1(mel_refined, mel_target, mel_mask)

    stop_labels = make_stop_labels(mel_lengths, max_len=T)  # (B,T)
    # You can optionally mask stop loss too (commonly mask to valid frames)
    bce = F.binary_cross_entropy_with_logits(stop_logits, stop_labels, reduction="none")
    bce = bce * mel_mask.float()
    stop_loss = bce.sum() / mel_mask.float().sum().clamp_min(1.0)

    total = w_mel * mel_loss + w_refined * refined_loss + w_stop * stop_loss
    return total, {
        "mel_l1": mel_loss.detach(),
        "refined_l1": refined_loss.detach(),
        "stop_bce": stop_loss.detach(),
    }
