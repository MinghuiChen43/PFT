def outer_change_b(obj):
    obj.ins.c = 1


class A(object):
    def __init__(self):
        self.a = 0


class B(object):
    def __init__(self):
        self.ins = A()
        self.b = 0

    def change_b(self):
        outer_change_b(self)
        print(self.ins.c)


b = B()
b.change_b()
