"""Public event interface for the application window."""

from monitor.events_archive import EventsArchiveMixin
from monitor.events_recording import EventsRecordingMixin


class EventsMixin(EventsRecordingMixin, EventsArchiveMixin):
    """Combine the archive browser with recording and retention."""
