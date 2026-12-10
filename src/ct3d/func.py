def volume(
        width: float, 
        height: float, 
        length: float
        ) -> float:
    return width * height * length


result: float = volume(1.0, 2.0, 3.0)
print(result)
