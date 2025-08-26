from abc import ABC, abstractmethod

class filter_base(ABC):
	def __init__(self, frame, landmarks):
		super().__init__()
		self.frame = frame
		self.landmarks = landmarks
	@abstractmethod
	def apply(self, frame, landmarks):
		"""
		Método abstracto para aplicar el filtro sobre el frame usando los landmarks.
		Debe ser implementado por cada filtro concreto.
		"""
		pass