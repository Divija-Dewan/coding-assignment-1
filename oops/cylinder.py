import math
from circle import Circle


class Cylinder(Circle):
    def __init__(self, radius=1.0, height=1.0):
        super().__init__(radius)
        self.height = height

    def get_area(self):
        return 2 * math.pi * self.radius * (self.radius + self.height)

    def get_volume(self):
        return super().get_area() * self.height