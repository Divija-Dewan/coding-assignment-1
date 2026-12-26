from point import Point
from circle import Circle
from cylinder import Cylinder


p1 = Point(1, 2)
p2 = Point(4, 6)

print("p1 + p2 =", p1 + p2)
print("p1 * 3 =", p1 * 3)
print(f"Distance = {p1.distance_to(p2):.2f}")

circle = Circle(3)
print(f"Circle area = {circle.get_area():.2f}")

cylinder = Cylinder(3, 5)
print(f"Cylinder surface area = {cylinder.get_area():.2f}")
print(f"Cylinder volume = {cylinder.get_volume():.2f}")

try:
    invalid_circle = Circle(-1)
except ValueError as error:
    print(error)