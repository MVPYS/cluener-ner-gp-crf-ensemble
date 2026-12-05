"""条件随机场 (CRF) 层
用于序列标注的 Viterbi 解码 + 负对数似然训练
"""
import torch
import torch.nn as nn


class CRF(nn.Module):
    def __init__(self, num_tags):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

        # BIO 转移约束：非法转移设为 -inf，引导模型学正确序列
        self._build_bio_constraint(num_tags)

    def _build_bio_constraint(self, num_tags):
        """构建 BIO 标签转移约束矩阵 + start/end 约束"""
        constraint = torch.zeros(num_tags, num_tags)
        for prev in range(num_tags):
            for curr in range(num_tags):
                if prev == 0:  # O
                    if curr > 0 and curr % 2 == 0:  # O -> I-X: 非法
                        constraint[prev, curr] = -1e9
                elif prev % 2 == 1:  # B-X
                    expected_i = prev + 1
                    if curr > 0 and curr % 2 == 0 and curr != expected_i:
                        constraint[prev, curr] = -1e9  # B-X -> I-Y (Y!=X)
                elif prev % 2 == 0 and prev > 0:  # I-X
                    if curr > 0 and curr % 2 == 0 and curr != prev:
                        constraint[prev, curr] = -1e9  # I-X -> I-Y (Y!=X)

        self.register_buffer("bio_constraint", constraint)

        # start_transitions: 不允许 I-X 作为序列第一个标签
        start_c = torch.zeros(num_tags)
        for tag in range(num_tags):
            if tag > 0 and tag % 2 == 0:  # I-X
                start_c[tag] = -1e9
        self.register_buffer("start_constraint", start_c)

        # end_transitions: 所有标签均可作为序列结束 (无额外约束)
        end_c = torch.zeros(num_tags)
        self.register_buffer("end_constraint", end_c)

    def forward(self, emissions, tags, mask):
        """负对数似然损失: NLL = log Z - score(x, y)"""
        return self._forward(emissions, tags, mask)

    def decode(self, emissions, mask):
        """Viterbi 解码返回最优标签序列"""
        return self._viterbi(emissions, mask)

    def _score_sentence(self, emissions, tags, mask):
        """计算给定标签序列的分数"""
        B, L, T = emissions.shape
        score = (self.start_transitions + self.start_constraint)[tags[:, 0]]
        for i in range(L):
            valid = mask[:, i]
            score += emissions[torch.arange(B, device=emissions.device), i, tags[:, i]] * valid
            if i > 0:
                prev_valid = mask[:, i - 1] & valid
                constrained_trans = self.transitions + self.bio_constraint
                score += constrained_trans[tags[:, i - 1], tags[:, i]] * prev_valid
        last = mask.sum(dim=1).long() - 1
        score += (self.end_transitions + self.end_constraint)[tags[torch.arange(B, device=emissions.device), last]]
        return score

    def _forward(self, emissions, tags, mask):
        """Forward 算法求 log Z，再返回 log Z - score(x, y)"""
        B, L, T = emissions.shape
        device = emissions.device
        # alpha_0 = emit_0 + start_trans + start_constraint
        alpha = emissions[:, 0] + (self.start_transitions + self.start_constraint).unsqueeze(0)
        for i in range(1, L):
            valid = mask[:, i].unsqueeze(-1)
            alpha_prev = alpha.unsqueeze(2)
            trans = self.transitions + self.bio_constraint
            trans = trans.unsqueeze(0)
            emit = emissions[:, i].unsqueeze(1)
            scores = alpha_prev + trans + emit
            alpha_new = torch.logsumexp(scores, dim=1)
            alpha = torch.where(valid, alpha_new, alpha)
        alpha = alpha + (self.end_transitions + self.end_constraint).unsqueeze(0)
        logZ = torch.logsumexp(alpha, dim=1)
        score = self._score_sentence(emissions, tags, mask)
        return (logZ - score).sum() / mask.sum().clamp(min=1)

    def _viterbi(self, emissions, mask):
        """Viterbi 解码"""
        B, L, T = emissions.shape
        device = emissions.device
        score = emissions[:, 0] + (self.start_transitions + self.start_constraint).unsqueeze(0)
        backpointers = []
        for i in range(1, L):
            valid = mask[:, i]
            score_prev = score.unsqueeze(2)
            trans = self.transitions + self.bio_constraint
            trans = trans.unsqueeze(0)
            emit = emissions[:, i].unsqueeze(1)
            scores = score_prev + trans + emit
            best_score, best_tag = scores.max(dim=1)
            backpointers.append(best_tag)
            score = torch.where(valid.unsqueeze(-1), best_score, score)
        score = score + (self.end_transitions + self.end_constraint).unsqueeze(0)
        _, best_last = score.max(dim=1)
        seq_lens = mask.sum(dim=1).long()
        paths = []
        for b in range(B):
            tags = [best_last[b].item()]
            for i in range(L - 2, -1, -1):
                if i < len(backpointers):
                    tags.insert(0, backpointers[i][b, tags[0]].item())
                else:
                    tags.insert(0, 0)
            paths.append(torch.tensor(tags[:seq_lens[b].item()], device=device))
        return paths
