import unittest

from types import SimpleNamespace

from perception.tracking import (
    ObjectTracker,
    TrackState,
)


def make_detection(
    colour="RED",
    box=(100, 100, 100, 100),
    centroid=None,
    confidence=None,
):
    x, y, width, height = box

    if centroid is None:
        centroid = (
            x + width / 2,
            y + height / 2,
        )

    return SimpleNamespace(
        colour=colour,
        bounding_box=box,
        centroid=centroid,
        confidence=confidence,
    )


class TestObjectTracker(unittest.TestCase):

    def setUp(self):
        self.tracker = ObjectTracker(
            iou_threshold=0.3,
            max_missed_frames=3,
            min_hits=2,
        )

    def test_creates_new_track(self):
        tracks = self.tracker.update([
            make_detection()
        ])

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, "TRACK-001")
        self.assertEqual(tracks[0].state, TrackState.TENTATIVE)

    def test_confirms_track_after_two_hits(self):
        self.tracker.update([
            make_detection()
        ])

        tracks = self.tracker.update([
            make_detection(
                box=(105, 100, 100, 100),
            )
        ])

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].state, TrackState.CONFIRMED)
        self.assertEqual(tracks[0].hits, 2)

    def test_preserves_track_id_between_frames(self):
        first = self.tracker.update([
            make_detection()
        ])[0]

        second = self.tracker.update([
            make_detection(
                box=(105, 100, 100, 100),
            )
        ])[0]

        self.assertEqual(
            first.track_id,
            second.track_id,
        )

    def test_different_classes_do_not_match(self):
        self.tracker.update([
            make_detection(colour="RED")
        ])

        tracks = self.tracker.update([
            make_detection(colour="BLUE")
        ])

        self.assertEqual(len(tracks), 2)
        self.assertEqual(
            tracks[0].track_id,
            "TRACK-001",
        )
        self.assertEqual(
            tracks[1].track_id,
            "TRACK-002",
        )

    def test_tracks_multiple_objects(self):
        tracks = self.tracker.update([
            make_detection(
                colour="RED",
                box=(100, 100, 100, 100),
            ),
            make_detection(
                colour="BLUE",
                box=(500, 100, 100, 100),
            ),
        ])

        self.assertEqual(len(tracks), 2)

        self.assertNotEqual(
            tracks[0].track_id,
            tracks[1].track_id,
        )

    def test_marks_missing_track_as_lost(self):
        self.tracker.update([
            make_detection()
        ])

        tracks = self.tracker.update([])

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].state, TrackState.LOST)
        self.assertEqual(tracks[0].missed_frames, 1)

    def test_recovers_lost_track(self):
        self.tracker.update([
            make_detection()
        ])

        self.tracker.update([])

        tracks = self.tracker.update([
            make_detection(
                box=(105, 100, 100, 100),
            )
        ])

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, "TRACK-001")
        self.assertEqual(tracks[0].missed_frames, 0)
        self.assertEqual(tracks[0].state, TrackState.CONFIRMED)

    def test_expires_track_after_maximum_missed_frames(self):
        self.tracker.update([
            make_detection()
        ])

        self.tracker.update([])
        self.tracker.update([])
        self.tracker.update([])

        self.assertEqual(len(self.tracker.get_tracks()), 1)

        self.tracker.update([])

        self.assertEqual(len(self.tracker.get_tracks()), 0)

    def test_new_id_after_old_track_expires(self):
        self.tracker.update([
            make_detection()
        ])

        for _ in range(4):
            self.tracker.update([])

        tracks = self.tracker.update([
            make_detection(
                box=(500, 100, 100, 100),
            )
        ])

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, "TRACK-002")

    def test_estimates_image_space_velocity(self):
        self.tracker.update([
            make_detection(
                box=(100, 100, 100, 100),
                centroid=(150, 150),
            )
        ])

        tracks = self.tracker.update([
            make_detection(
                box=(110, 105, 100, 100),
                centroid=(160, 155),
            )
        ])

        self.assertEqual(
            tracks[0].velocity_px_per_frame,
            (10, 5),
        )

    def test_calculates_iou(self):
        iou = ObjectTracker.calculate_iou(
            (0, 0, 100, 100),
            (50, 0, 100, 100),
        )

        self.assertAlmostEqual(iou, 1 / 3)

    def test_no_overlap_has_zero_iou(self):
        iou = ObjectTracker.calculate_iou(
            (0, 0, 100, 100),
            (200, 200, 100, 100),
        )

        self.assertEqual(iou, 0.0)

    def test_filters_lost_tracks(self):
        self.tracker.update([
            make_detection()
        ])

        self.tracker.update([])

        self.assertEqual(
            len(self.tracker.get_tracks(include_lost=True)),
            1,
        )

        self.assertEqual(
            len(self.tracker.get_tracks(include_lost=False)),
            0,
        )

    def test_resets_tracker(self):
        self.tracker.update([
            make_detection()
        ])

        self.tracker.reset()

        self.assertEqual(len(self.tracker.get_tracks()), 0)
        self.assertEqual(self.tracker.frame_count, 0)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ObjectTracker(iou_threshold=1.5)

        with self.assertRaises(ValueError):
            ObjectTracker(max_missed_frames=-1)

        with self.assertRaises(ValueError):
            ObjectTracker(min_hits=0)


if __name__ == "__main__":
    unittest.main()
