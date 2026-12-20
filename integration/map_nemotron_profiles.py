
from pathlib import Path
import argparse
import pandas as pd

# Generator에 필요한 입력 변수
GENERATOR_COLS = [
    "GEN_Z",
    "GEND_F", "GEND_O", "GEND_PNO",
    "EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6"
]

# Nemotron 학력 -> Generator 학력 코드
EDUCATION_MAP = {
    "무학": 1,
    "초등학교": 1,
    "중학교": 1,
    "고등학교": 2,
    "2~3년제 전문대학": 3,
    "4년제 대학교": 4,
    "대학원": 5
}


def map_profiles(input_path, output_path):

    # 1. Parquet에서 필요한 변수만 불러오기
    df = pd.read_parquet(
        input_path,
        columns=["uuid", "age", "sex", "education_level"]
    )

    print("Original profiles:", len(df))

    # 2. Gen Z / Millennial만 추출
    # 팀에서 합의한 2026년 기준 근사 연령 구간
    df = df[df["age"].between(19, 45)].copy()

    # 3. 누락된 값 확인
    if df[["uuid", "age", "sex", "education_level"]].isna().any().any():
        raise ValueError("필수 변수에 결측치가 있습니다.")

    if df["uuid"].duplicated().any():
        raise ValueError("중복된 uuid가 있습니다.")

    # 4. 세대 매핑
    df["GEN_Z"] = (df["age"] <= 29).astype(int)

    # 5. 성별 매핑
    unknown_sex = set(df["sex"].unique()) - {"남자", "여자"}

    if unknown_sex:
        raise ValueError(f"알 수 없는 성별: {unknown_sex}")

    df["GEND_F"] = (df["sex"] == "여자").astype(int)
    df["GEND_O"] = 0
    df["GEND_PNO"] = 0

    # 6. 학력 매핑
    df["EDU_CODE"] = df["education_level"].map(EDUCATION_MAP)

    if df["EDU_CODE"].isna().any():
        unknown = df.loc[
            df["EDU_CODE"].isna(), "education_level"
        ].unique()
        raise ValueError(f"매핑되지 않은 학력: {unknown}")

    for i in [1, 2, 3, 5]:
        df[f"EDU_{i}"] = (df["EDU_CODE"] == i).astype(int)

    df["EDU_6"] = 0

    # 7. 최종 Generator 입력 데이터 생성
    result = df[["uuid"] + GENERATOR_COLS].copy()

    # 8. 결과 저장
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 9. 결과 확인
    print("\nMapping completed!")
    print("Mapped profiles:", len(result))
    print("\nGeneration counts:")
    print(result["GEN_Z"].value_counts())
    print("\nSample:")
    print(result.head(10).to_string(index=False))
    print("\nSaved to:", output_path.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Map Nemotron profiles to Generator inputs"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to Nemotron Extended Parquet file"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "outputs" / "nemotron_mapped.csv"
    )

    args = parser.parse_args()

    map_profiles(args.input, args.output)
