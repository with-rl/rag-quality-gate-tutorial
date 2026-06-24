"""RAG 품질 게이트 테스트 (실습용 목업).

실제 Ragas 채점은 하지 않습니다. 대신 같은 폴더의 `scores.json`에 적힌
'미리 계산된 점수'를 읽어 임계값(THRESHOLDS)과 비교만 합니다.

- 모든 점수가 임계값 이상이면  → 테스트 통과(=배포 허용)
- 하나라도 미달이면          → assert 실패(=배포 차단)

PR에서 scores.json의 숫자만 바꿔도 GitHub Actions 체크가 통과/실패하는 것을
눈으로 확인할 수 있습니다. (pip install pytest 만으로 실행됩니다)
"""
import json
from pathlib import Path

# 통과 기준선. 운영에서는 시스템이 좋아질수록 조금씩 올립니다.
THRESHOLDS = {
    "faithfulness": 0.75,
    "context_recall": 0.70,
}

SCORES_FILE = Path(__file__).parent / "scores.json"


def load_scores() -> dict:
    """미리 계산된 평가 점수를 읽어옵니다 (실제로는 Ragas 결과 CSV 자리)."""
    with open(SCORES_FILE, encoding="utf-8") as f:
        return json.load(f)


def test_rag_quality_gate():
    """점수가 모두 임계값 이상인지 검사합니다. 미달 시 실패 → 배포 차단."""
    scores = load_scores()

    failures = [
        f"{metric}: {scores.get(metric, 0):.2f} < {threshold}"
        for metric, threshold in THRESHOLDS.items()
        if scores.get(metric, 0) < threshold
    ]

    assert not failures, "품질 게이트 실패 → 배포 차단:\n" + "\n".join(failures)

    print("\n[품질 게이트 통과] 모든 메트릭이 기준을 만족합니다.")
