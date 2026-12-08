"""Public Pair/Node input contracts; AST-only fixture parsing, no host eval/exec."""
import ast
from copy import deepcopy

CONTRACTS={
 'Pair':'class Pair:\n    def __init__(self, a, b):\n        self.a = a\n        self.b = b',
 'Node':'class Node:\n    def __init__(self, data):\n        self.data = data\n        self.left = None\n        self.right = None'}

def fixture(value,context):
    if isinstance(value,ast.Name):return deepcopy(context[value.id])
    if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id in CONTRACTS and not value.keywords:
        args=[ast.literal_eval(x) for x in value.args]
        if len(args)!=(2 if value.func.id=='Pair' else 1):raise ValueError('Invalid public fixture constructor')
        return {'__codereason_fixture__':value.func.id,'args':args,'attrs':{'left':None,'right':None} if value.func.id=='Node' else {}}
    return ast.literal_eval(value)

def transformed_tests(task):
    allowed=task.get('fixture_types',[])
    if not allowed or any(x not in CONTRACTS for x in allowed):raise ValueError('Unknown fixture contract')
    context={}
    for statement in ast.parse(task.get('test_setup_code','')).body:
        if not isinstance(statement,ast.Assign) or len(statement.targets)!=1:raise ValueError('Unsupported fixture setup')
        target=statement.targets[0];value=fixture(statement.value,context)
        if isinstance(target,ast.Name):context[target.id]=value
        elif isinstance(target,ast.Attribute):
            chain=[]
            while isinstance(target,ast.Attribute):chain.append(target.attr);target=target.value
            if not isinstance(target,ast.Name) or any(k not in ('left','right') for k in chain):raise ValueError('Invalid fixture attribute')
            node=context[target.id]
            for key in reversed(chain[1:]):node=node['attrs'][key]
            node['attrs'][chain[0]]=value
        else:raise ValueError('Invalid fixture assignment')
    class Transform(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Name) and node.func.id in allowed:return ast.parse(repr(fixture(node,context)),mode='eval').body
            return self.generic_visit(node)
        def visit_Name(self,node):
            return ast.parse(repr(context[node.id]),mode='eval').body if node.id in context else node
    return [ast.unparse(ast.fix_missing_locations(Transform().visit(ast.parse(test)))) for test in task['tests']]
