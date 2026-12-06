import csv
import shutil
import time
from pathlib import Path

import test_cylinder_multi_distance as distance_test


# ============================================================
# AUTOMOU M5.4.4: MULTI-BEARING VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "multi_bearing_validation"
)

CSV_PATH = RESULT_DIR / "multi_bearing_results.csv"

TEST_DISTANCE = 5.0

TEST_BEARINGS = [-35, -20, 0, 20, 35]

ACCEPTANCE_ERROR_PERCENT = 2.0

POSE_VERIFICATION_ATTEMPTS = 3
POSE_VERIFICATION_DELAY = 0.5


# ============================================================
# CSV REPORTING
# ============================================================

FIELDNAMES = [
    "target_distance_m",
    "target_bearing_deg",
    "ground_truth_m",
    "estimated_range_m",
    "absolute_error_m",
    "percentage_error",
    "bearing_deg",
    "bbox",
    "truncated",
    "status",
    "scene_restoration_status"
]


def save_results(results, restoration_status):

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()

        for result in results:

            row = dict(result)

            row["scene_restoration_status"] = (
                restoration_status
            )

            writer.writerow(row)

    print(f"\nCSV saved: {CSV_PATH}")


# ============================================================
# SCENE RESTORATION
# ============================================================

def restore_original_position(original):

    print("\n===== RESTORING ORIGINAL CYLINDER POSITION =====")

    try:

        distance_test.set_cylinder_pose(
            original["x"],
            original["y"],
            original["z"]
        )

        for attempt in range(
            1,
            POSE_VERIFICATION_ATTEMPTS + 1
        ):

            try:

                restored = distance_test.get_model_pose(
                    distance_test.CYLINDER_NAME
                )

                position_error = (
                    (restored["x"] - original["x"]) ** 2
                    + (restored["y"] - original["y"]) ** 2
                    + (restored["z"] - original["z"]) ** 2
                ) ** 0.5

                if position_error <= 0.01:

                    print(
                        f"Restored position: "
                        f"({restored['x']:.3f}, "
                        f"{restored['y']:.3f}, "
                        f"{restored['z']:.3f})"
                    )

                    print("Restoration verification: PASS")

                    return "RESTORED"

                print(
                    f"Attempt {attempt}: position mismatch "
                    f"({position_error:.4f} m)"
                )

            except Exception as error:

                print(
                    f"Attempt {attempt}: "
                    f"pose verification failed: {error}"
                )

            if attempt < POSE_VERIFICATION_ATTEMPTS:

                time.sleep(POSE_VERIFICATION_DELAY)

        print(
            "WARNING: Could not verify cylinder restoration."
        )

        return "UNVERIFIED"

    except Exception as error:

        print(f"RESTORATION ERROR: {error}")

        return "RESTORATION_ERROR"


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Redirect the imported experiment's image output.
    distance_test.RESULT_DIR = RESULT_DIR

    print("=" * 70)
    print("AUTOMOU M5.4.4 MULTI-BEARING VALIDATION")
    print("=" * 70)

    print(f"\nFixed distance: {TEST_DISTANCE} m")
    print(f"Test bearings: {TEST_BEARINGS}")
    print(f"Acceptance error: {ACCEPTANCE_ERROR_PERCENT}%")

    # Preserve original cylinder position.
    original = distance_test.get_model_pose(
        distance_test.CYLINDER_NAME
    )

    print("\n===== ORIGINAL CYLINDER POSITION =====")

    print(
        f"X: {original['x']:.3f}, "
        f"Y: {original['y']:.3f}, "
        f"Z: {original['z']:.3f}"
    )

    results = []

    restoration_status = "RESTORATION_PENDING"

    try:

        for bearing in TEST_BEARINGS:

            print("\n" + "=" * 70)
            print(f"TESTING WORLD BEARING: {bearing} degrees")
            print("=" * 70)

            try:

                distance_test.RELATIVE_BEARING_DEG = bearing

                result = distance_test.run_distance_test(
                    TEST_DISTANCE
                )

                result["target_bearing_deg"] = bearing

                # Preserve this test's image before the next
                # test overwrites distance_5m.png.
                source_image = RESULT_DIR / "distance_5m.png"

                destination_image = (
                    RESULT_DIR
                    / f"bearing_{bearing:+03d}deg.png"
                )

                if source_image.exists():

                    shutil.copy2(
                        source_image,
                        destination_image
                    )

                results.append(result)

            except Exception as error:

                print("\nTEST ERROR:", error)

                results.append({
                    "target_distance_m": TEST_DISTANCE,
                    "target_bearing_deg": bearing,
                    "ground_truth_m": "",
                    "estimated_range_m": "",
                    "absolute_error_m": "",
                    "percentage_error": "",
                    "bearing_deg": "",
                    "bbox": "",
                    "truncated": "",
                    "status": "ERROR"
                })

    finally:

        # Save experiment measurements before attempting cleanup.
        # This ensures a cleanup failure cannot erase the report.
        print("\n===== SAVING EXPERIMENT RESULTS =====")

        save_results(
            results,
            restoration_status
        )

        # Restore and independently verify the original scene.
        restoration_status = restore_original_position(
            original
        )

        # Update the CSV with the final restoration status.
        save_results(
            results,
            restoration_status
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    failed = sum(
        result["status"] == "FAIL"
        for result in results
    )

    invalid = sum(
        result["status"] in (
            "DETECTION_FAILED",
            "TRUNCATED",
            "ERROR"
        )
        for result in results
    )

    print("\n" + "=" * 70)
    print("M5.4.4 MULTI-BEARING VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Invalid/error: {invalid}")

    print(
        f"Scene restoration: {restoration_status}"
    )

    print("\n===== RESULTS =====")

    for result in results:

        print(
            f"{result['target_bearing_deg']:>4} degrees | "
            f"{str(result['estimated_range_m']):>10} m | "
            f"{str(result['percentage_error']):>8}% | "
            f"{result['status']}"
        )

    if (
        passed == len(TEST_BEARINGS)
        and restoration_status == "RESTORED"
    ):

        print("\nOVERALL RESULT: PASS")

    else:

        print("\nOVERALL RESULT: NOT PASSED")

    print("\nCSV:", CSV_PATH)

    print("=" * 70)
    print("MULTI-BEARING VALIDATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
