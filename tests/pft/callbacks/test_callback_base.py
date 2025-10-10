"""Tests for callback base class."""

import pytest
from pft.callbacks.callback_base import Callback


@pytest.mark.unit
class TestCallbackBase:
    """Test the base Callback class."""

    def test_callback_instantiation(self):
        """Test that callback can be instantiated."""
        callback = Callback()
        assert callback is not None

    def test_callback_methods_exist(self):
        """Test that all callback methods exist and are callable."""
        callback = Callback()

        # Test a few key methods
        assert hasattr(callback, "on_fit_start")
        assert hasattr(callback, "on_comm_round_start")
        assert hasattr(callback, "on_train_loop_start")
        assert hasattr(callback, "on_backward_end")
        assert hasattr(callback, "on_fit_end")

        # Test they are callable
        assert callable(callback.on_fit_start)
        assert callable(callback.on_backward_end)

    def test_callback_methods_accept_kwargs(self):
        """Test that callback methods accept keyword arguments."""
        callback = Callback()

        # Should not raise errors
        callback.on_fit_start(trainer=None)
        callback.on_backward_end(client=None, trainer=None)
        callback.on_fit_end()


@pytest.mark.unit
class TestCustomCallback:
    """Test creating a custom callback."""

    def test_custom_callback_override(self):
        """Test that custom callback can override methods."""

        class TestCallback(Callback):
            def __init__(self):
                super().__init__()
                self.calls = []

            def on_fit_start(self, *args, **kwargs):
                self.calls.append("fit_start")

            def on_backward_end(self, *args, **kwargs):
                self.calls.append("backward_end")

        callback = TestCallback()
        callback.on_fit_start()
        callback.on_backward_end()

        assert callback.calls == ["fit_start", "backward_end"]
