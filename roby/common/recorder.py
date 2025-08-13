from typing import Optional, Union
from dataclasses import asdict
import threading
import queue
import glob
import time
import os

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from roby.common.utils import WindowAverageMeter


class EpisodeRecorder:
    def __init__(
        self,
        episode_id: Optional[int] = None,
        record_devices: dict[str, dict] = None,
        save_dir: Optional[str] = None,
        fps: Union[int, float] = 30.0,
        tolerance_ms: float = 20,
    ):
        """
        Start teleoperate and record an episode.
        Args:
            episode_id (str, optional): Unique identifier for the episode. If None, a random ID will be generated.
            record_devices (dict, optional): Dictionary of devices to record, with device names as keys and their configurations as values.
            fps (Union[int, float], optional): Frames per second for the recording. Default is 30.0.
            save_dir (str, optional): Directory where the episode data will be saved. If None, defaults to the current directory.
            buffer_size (int, optional): Size of the buffer for storing frames before writing to disk. Default is 10.
            queue_size (int, optional): Maximum size of the queue for storing frames. Default is 1000.
        """

        self.episode_id = episode_id
        self.record_devices = record_devices or {}
        self.save_dir = save_dir
        self.fps = fps
        self.fps_tracker = WindowAverageMeter(window_size=10)
        self.tolerance_ms = tolerance_ms

        self._current_frames = []
        self.num_frames = 0
        self.last_frame = None
        self._writer_thread = None

        self._stop_record_event = threading.Event()
        self._record_thread = None

        self.last_timestamp = None

    def _record_loop(self):
        """ Continuously read frames from the devices and store them in the current frames list."""
        while not self._stop_record_event.is_set():
            frame = {}
            timestamps = []
            device_outputs = {}
            for device_name, device in self.record_devices.items():
                if not hasattr(device, 'async_read'):
                    continue
                device_output = device.async_read()
                device_outputs[device_name] = device_output
                timestamps.append(device_output.timestamp)
                for key, value in asdict(device_output).items():
                    if value is None:
                        continue
                    if key in device_output._image_keys():
                        _, value = cv2.imencode(".jpg", value)
                        value = value.tobytes()
                    elif isinstance(value, np.ndarray):
                        value = value.tolist()
                    frame[f"{device_name}/{key}"] = value

            assert max(timestamps) - min(timestamps) < self.tolerance_ms, "Timestamps from different devices are too far apart."
            frame["timestamp"] = np.mean(timestamps)
            self._current_frames.append(frame)
            self.num_frames += 1
            device_outputs["timestamp"] = frame["timestamp"]
            device_outputs["timestep"] = self.num_frames
            self.last_frame = device_outputs

            if self.last_timestamp is not None:
                timestamp = time.time()
                elapsed = timestamp - self.last_timestamp
                self.fps_tracker.update(elapsed)
            self.last_timestamp = time.time()

    def stop_record_thread(self):
        """Stop the recording thread."""
        if self._record_thread and self._record_thread.is_alive():
            self._stop_record_event.set()
            self._record_thread.join()
            self._record_thread = None
        self._stop_record_event.clear()

    def new_episode(self):
        """
        Start a new episode with a new episode ID.
        Args:
            episode_id (int, optional): Unique identifier for the new episode. If None, a random ID will be generated.
        """
        if self.episode_id is None:
            self.episode_id = len(glob.glob(os.path.join(self.save_dir, "*.parquet"))) + 1
        # else:
        #     self.episode_id += 1
        
        # restart the recording
        self.stop_record_thread()
        self._current_frames = []
        self.num_frames = 0
        self.last_timestamp = None
        self._record_thread = threading.Thread(target=self._record_loop, daemon=True)
        self._record_thread.start()
        print(f"Started recording episode {self.episode_id}.")

    def _write_episode(self, episode_id, frames):
        """
        Write the recorded episode to disk.
        This method is called by the writer thread to save the current frames to a Parquet file.
        """
        if not frames:
            print("No frames recorded for this episode.")
            return
        
        df = pd.DataFrame(frames)
        save_path = os.path.join(self.save_dir, f"episode_{episode_id:05d}.parquet")
        pq.write_table(pa.Table.from_pandas(df), save_path)
        print(f"Episode {episode_id} saved to {save_path}.")

    def save_episode(self):
        """
        Save the recorded episode to disk.
        The episode data is saved as a Parquet file in the specified save directory.
        """        
        self.stop_record_thread()

        if self._writer_thread and self._writer_thread.is_alive():
            self._writer_thread.join()

        self._writer_thread = threading.Thread(
            target=self._write_episode,
            args=(self.episode_id, self._current_frames),
            daemon=True
        )
        self._writer_thread.start()

    def close(self):
        """
        Close the recorder, stopping any ongoing recording and saving the current episode.
        """
        if self._writer_thread and self._writer_thread.is_alive():
            self._writer_thread.join()
        self._current_frames = []
        self.num_frames = 0
        print("Recorder closed.")

    @property
    def reading_fps(self):
        """Get the current frames per second."""
        return 1 / self.fps_tracker.avg if self.fps_tracker.avg is not None else 0

    @property
    def total_frames(self):
        """Get the total number of frames recorded in the current episode."""
        return self.num_frames