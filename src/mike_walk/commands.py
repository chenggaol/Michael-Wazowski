"""STEP 3: what we ask Mike to do. Here: a target speed that changes every few seconds."""

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

import ctypes

@dataclass(kw_only=True)
class SpeedCommandCfg(CommandTermCfg):
  forward: tuple[float, float]  # [m/s]
  sideways: tuple[float, float]  # [m/s], + is left
  turn: tuple[float, float]  # [rad/s], + is left
  stand_prob: float = 0.1  # Share of commands that say "stand still".
  zero_prob: float = 0.4   # Chance of zeroing each direction, makes sure all direction combinations are achieved
  keyboard: bool = False   # True when playing

  def build(self, env):
    return SpeedCommand(self, env)

def key_down(code: int) -> bool:
  """True while this key is held (Windows only)."""
  return bool(ctypes.windll.user32.GetAsyncKeyState(code) & 0x8000)

class SpeedCommand(CommandTerm):
  cfg: SpeedCommandCfg

  def __init__(self, cfg: SpeedCommandCfg, env):
    super().__init__(cfg, env)
    self._command = torch.zeros(self.num_envs, 3, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """[num_envs, 3]: forward, sideways, turn."""
    return self._command

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Pick new random targets for these robots."""
    ranges = (self.cfg.forward, self.cfg.sideways, self.cfg.turn)
    for i, (low, high) in enumerate(ranges):
      self._command[env_ids, i] = torch.empty(
        len(env_ids), device=self.device
      ).uniform_(low, high)
    skip = torch.rand(len(env_ids), 3, device=self.device) < self.cfg.zero_prob   # [n, 3]
    self._command[env_ids] *= ~skip
    stand = torch.rand(len(env_ids), device=self.device) < self.cfg.stand_prob
    self._command[env_ids[stand]] = 0.0

  #controls
  #left and right arrow keys = turn in place
  #left/right + up/down = turn and walk
  #shift + left/right = slide sideways
  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if not self.cfg.keyboard:
      return  # Training: keep the random target.
    shift, left, up, right, down = (key_down(k) for k in (0x10, 0x25, 0x26, 0x27, 0x28))
    side = self.cfg.sideways[1] * left + self.cfg.sideways[0] * right
    turn = self.cfg.turn[1] * left + self.cfg.turn[0] * right
    self._command[:, 0] = self.cfg.forward[1] * up + self.cfg.forward[0] * down
    self._command[:, 1] = side if shift else 0.0
    self._command[:, 2] = 0.0 if shift else turn

  def _update_metrics(self) -> None:
    pass
