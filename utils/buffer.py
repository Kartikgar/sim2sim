import numpy as np

class ObsBuffer:
    def __init__(self, config):
        self.config = config
        if type(config) is dict:
            self.history_length = config["history_length"]
            self.num_obs = config["num_obs"]
        else:
            self.history_length = config.obs_history_length
            self.num_obs = config.num_obs

        self._create_obs_buffer(self.history_length)


    def _create_obs_buffer(self, history_length: int):
        """Initializes an observation buffer for history management."""
        self._obs_history_len = history_length
        self._obs_buffer = np.zeros((history_length, self.num_obs))
        self._obs_buffer_ptr = 0

    def _update_obs_buffer(self, obs: np.ndarray):
        """Updates the observation buffer with the latest observation.
        This method maintains a circular buffer to store the last `history_length` observations.
        """
        self._obs_buffer[self._obs_buffer_ptr] = obs
        self._obs_buffer_ptr = (self._obs_buffer_ptr + 1) % self._obs_history_len        

    def _get_obs_history(self):
        self._get_obs_history_new_first()

    def _get_obs_history_new_first(self):
        """Returns the observation history in reverse temporal order (newest to oldest)."""
        start = self._obs_buffer_ptr
        end = start + self._obs_history_len
        idxs = np.mod(np.arange(start, end), self._obs_history_len)
        return self._obs_buffer[idxs[::-1]]

    def _get_obs_history_old_first(self):
        """Returns the observation history in reverse temporal order (oldest to newest)."""
        start = self._obs_buffer_ptr
        end = start + self._obs_history_len
        idxs = np.mod(np.arange(start, end), self._obs_history_len)
        return self._obs_buffer[idxs]
