from pointit.ros.model_overlay import overlay_waffle_model


def test_waffle_overlay_disables_duplicate_odom_tf_without_mutating_source():
    source = "<model><publish_odom_tf>true</publish_odom_tf></model>"
    updated = overlay_waffle_model(source)
    assert "<publish_odom_tf>false</publish_odom_tf>" in updated
    assert "<publish_odom_tf>true</publish_odom_tf>" in source


def test_waffle_overlay_requires_expected_stock_setting():
    try:
        overlay_waffle_model("<model/>")
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:
        raise AssertionError("Unexpectedly accepted a model without the stock odom TF setting")


def test_waffle_overlay_applies_configured_virtual_camera_pitch_only_to_link_pose():
    source = (
        "<model><publish_odom_tf>true</publish_odom_tf>"
        '<link name="camera_rgb_frame">'
        "<inertial><pose>0.069 -0.047 0.107 0 0 0</pose></inertial>"
        "<pose>0.069 -0.047 0.107 0 0 0</pose></link></model>")
    camera = {
        "camera_x_m": 0.069,
        "camera_y_m": -0.047,
        "camera_height_m": 0.107,
        "pitch_down_deg": -8.0,
    }

    updated = overlay_waffle_model(source, camera)
    assert "<inertial><pose>0.069 -0.047 0.107 0 0 0</pose></inertial>" in updated
    assert "<pose>0.06900000 -0.04700000 0.10700000 0.00000000 -0.13962634 0.00000000</pose>" in updated
    assert "<pose>0.069 -0.047 0.107 0 0 0</pose></link>" in source
