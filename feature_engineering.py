
import pandas as pd


def add_hr_features(data):

    data = data.copy()

    # 1. Experience Group
    data["ExperienceGroup"] = pd.cut(
        data["TotalWorkingYears"],
        bins=[-1, 5, 10, 20, 50],
        labels=[
            "Beginner",
            "Intermediate",
            "Experienced",
            "Senior"
        ]
    )

    # 2. Tenure Group
    data["TenureGroup"] = pd.cut(
        data["YearsAtCompany"],
        bins=[-1, 2, 5, 10, 50],
        labels=[
            "New",
            "Short",
            "Medium",
            "Long"
        ]
    )

    # 3. Company Experience Ratio
    data["CompanyExperienceRatio"] = (
        data["YearsAtCompany"] /
        (data["TotalWorkingYears"] + 1)
    )

    # 4. Promotion Gap
    data["PromotionGap"] = (
        data["YearsAtCompany"] -
        data["YearsSinceLastPromotion"]
    )

    # 5. Role Tenure Ratio
    data["RoleTenureRatio"] = (
        data["YearsInCurrentRole"] /
        (data["YearsAtCompany"] + 1)
    )

    return data
