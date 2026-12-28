"""Training-free draft tokens, always checked by the target model in one forward pass."""

from __future__ import annotations


class SuffixDraft:
    """An online suffix search confined to this request's own accepted tokens.

    Only the most recent candidates for a token are searched. This cuts the
    worst-case work on highly repetitive inputs. A draft can affect performance
    but never makes a token eligible for emission without target verification.
    """

    def __init__(self, prompt):
        self.history = list(prompt)
        self.positions = {}
        for i, t in enumerate(prompt):
            self.positions.setdefault(t, []).append(i)
        self.generated = 0
        self.misses = 0
        self.cooldown = 0

    def propose(self, output, width):
        if width < 1 or not output:
            return []
        for t in output[self.generated :]:
            self.positions.setdefault(t, []).append(len(self.history))
            self.history.append(t)
        self.generated = len(output)
        if self.cooldown:
            self.cooldown -= 1
            return []
        best, after = 1, None
        n = len(self.history)
        end = n - 1
        for prev in reversed(self.positions[self.history[end]][-33:-1]):
            k = 1
            while k < min(prev + 1, 32) and self.history[prev - k] == self.history[end - k]:
                k += 1
            if k > best:
                best, after = k, prev + 1
            if k == 32:
                break
        if after is None:
            return []
        # Periodic continuation is allowed when the match overlaps the suffix.
        period = n - after
        return [self.history[after + i % period] for i in range(width)]

    def observe(self, accepted):
        self.misses = 0 if accepted else self.misses + 1
        if self.misses >= 3:
            self.cooldown, self.misses = 4, 0


def verify(predictions, draft, stop_ids):
    """Accept matching target predictions through the first mismatch or EOS."""
    if len(predictions) != len(draft) + 1:
        raise ValueError("one bonus position required")
    for i, guess in enumerate(draft):
        actual = predictions[i]
        if guess != actual or actual in stop_ids:
            return predictions[: i + 1], i + int(guess == actual)
    return predictions, len(draft)
