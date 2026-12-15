import numpy as np
import re


"""
Classes in this file are used to parse, manipulate and export Boolean models in PhysiBoSS .bnd/.cfg format.
"""

class Operator:
    def __init__(self, node_1, node_2, operator):
        self.node_1 = node_1
        self.node_2 = node_2
        self.operator = operator

    def __repr__(self):
        if self.node_2 is None:
            return f"({self.operator}{self.node_1})"
        else:
            return f"({self.node_1} {self.operator} {self.node_2})"
    def export(self):
        if self.node_2 is None:
            return f"({self.operator} {self.node_1.export()})"
        else:
            return f"({self.node_1.export()} {self.operator} {self.node_2.export()})"
    def get_children(self):
        if self.node_2 is None:
            return [self.node_1]
        else:
            return [self.node_1, self.node_2]
    def get_all_children(self, allowed_category=None):
        children = [self.node_1, self.node_2]
        if (allowed_category is not None):
            children = [child for child in children if any(isinstance(child, c) for c in allowed_category)]
        children = [child for child in children if child is not None]
        children += self.node_1.get_all_children(allowed_category)
        if (self.node_2 is not None):
            children += self.node_2.get_all_children(allowed_category)
        return children
    def mutate_operator(self):
        if (self.node_2 is None):
            raise Exception("Cannot mutate unary operator")
        self.operator = np.random.choice(sorted(set(['&', '|', '+', '-', '*', '/']) - set([self.operator])))
    def replace_child(self, new_child):
        if (self.node_2 is None):
            self.node_1 = new_child
        else:
            if (np.random.choice([True, False])):
                self.node_1 = new_child
            else:
                self.node_2 = new_child

class TernaryOperator:
    def __init__(self, node_1, node_2, node_3):
        self.node_1 = node_1
        self.node_2 = node_2
        self.node_3 = node_3

    def __repr__(self):
        return f"({self.node_1} ? {self.node_2} : {self.node_3})"
    def export(self):
        return f"({self.node_1.export()} ? {self.node_2.export()} : {self.node_3.export()})"
    def get_children(self):
        return [self.node_1, self.node_2, self.node_3]
    def get_all_children(self, allowed_category=None):
        children = [self.node_1, self.node_2, self.node_3]
        if (allowed_category is not None):
            children = [child for child in children if isinstance(child, allowed_category)]
        children += self.node_1.get_all_children(allowed_category)
        children += self.node_2.get_all_children(allowed_category)
        children += self.node_3.get_all_children(allowed_category)
        return children
    def replace_child(self, new_child):
        replace = np.random.choice([0,1,2])
        if (replace == 0):
            self.node_1 = new_child
        elif (replace == 1):
            self.node_2 = new_child
        else:
            self.node_3 = new_child

class Node:
    def __init__(self, name):
        self.name = name
        self.logic = None 
        self.up = None 
        self.down = None
        self.value = None
        self.replaced = None
    def __repr__(self):
        if (self.replaced is not None):
            return self.replaced.__repr__()
        return "NODE_" + self.name
    def export(self):
        if (self.replaced is not None):
            return self.replaced.export()
        return self.name
    def get_children(self):
        return []
    def get_all_children(self, allowed_category=None):
        if (self.replaced is not None):
            return self.replaced.get_all_children()
        if (allowed_category is None or any(isinstance(self, c) for c in allowed_category)):
            return [self]
        return []

class Parameter:
    def __init__(self, name):
        self.name = name
        self.value = None
    def __repr__(self):
        return "PARAM_" + self.name
    def export(self):
        return self.name
    def get_children(self):
        return []
    def get_all_children(self, allowed_category=None):
        if (allowed_category is None or any(isinstance(self, c) for c in allowed_category)):
            return [self]
        return []

class Symbol:
    def __init__(self, name):
        self.name = name
    def __repr__(self):
        return "SYMBOL_" + self.name
    def export(self):
        return self.name
    def get_children(self):
        return []
    def get_all_children(self, allowed_category=None):
        if (allowed_category is None or any(isinstance(self, c) for c in allowed_category)):
            return [self]
        return []

class Logic:
    def __repr__(self):
        return "@LOGIC"
    def export(self):
        return "@logic"
    def get_children(self):
        return []
    def get_all_children(self, allowed_category=None):
        if (allowed_category is None or any(isinstance(self, c) for c in allowed_category)):
            return [self]
        return []

class Parser:
    TOKEN_REGEX = r'\s*([&|!\*\+\-\/\?:]|@logic|\$?[A-Za-z_]\w*|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[()])'
    
    def __init__(self, tokens, nodes, variables):
        tokens = tokens.replace(";", "")
        self.tokens = Parser.tokenize(tokens)
        self.pos = 0
        self.nodes = nodes 
        self.variables = variables

    @staticmethod
    def tokenize(expression):
        tokens = []
        pos = 0
        while pos < len(expression):
            match = re.match(Parser.TOKEN_REGEX, expression[pos:])
            if not match:
                raise SyntaxError(f"Invalid token starting at: '{expression[pos:]}'")
            token = match.group(1)
            tokens.append(token)
            pos += match.end()
        tokens.append('EOF')
        return tokens

    def get_symbol(self, token):
        if token in self.nodes:
            return self.nodes[token]
        elif token in self.variables:
            return self.variables[token]
        return Symbol(token)

    def current(self):
        return self.tokens[self.pos]

    def eat(self, token):
        if self.current() == token:
            self.pos += 1
        else:
            raise SyntaxError(f"Expected '{token}' but found '{self.current()}'")

    def parse(self):
        node = self.parse_expression()
        if self.current() != 'EOF':
            raise SyntaxError("Extra token at the end")
        return node

    def parse_expression(self):
        return self.parse_conditional()

    def parse_conditional(self):
        condition = self.parse_logical_or()
        if self.current() == '?':
            self.eat('?')
            then_expr = self.parse_expression()
            if self.current() != ':':
                raise SyntaxError("Expected ':' in conditional expression")
            self.eat(':')
            else_expr = self.parse_expression()
            condition = TernaryOperator(condition, then_expr, else_expr)
        return condition

    def parse_logical_or(self):
        node = self.parse_logical_and()
        while self.current() == '|':
            op = self.current()
            self.eat(op)
            right = self.parse_logical_and()
            node = Operator(node, right, op)
        return node

    def parse_logical_and(self):
        node = self.parse_additive()
        while self.current() == '&':
            op = self.current()
            self.eat(op)
            right = self.parse_additive()
            node = Operator(node, right, op)
        return node

    def parse_additive(self):
        node = self.parse_multiplicative()
        while self.current() in ('+', '-'):
            op = self.current()
            self.eat(op)
            right = self.parse_multiplicative()
            node = Operator(node, right, op)
        return node

    def parse_multiplicative(self):
        node = self.parse_unary()
        while self.current() in ('*', '/'):
            op = self.current()
            self.eat(op)
            right = self.parse_unary()
            node = Operator(node, right, op)
        return node

    def parse_unary(self):
        if self.current() == '!':
            op = self.current()
            self.eat(op)
            operand = self.parse_unary()
            # For unary operators, use node_1 for operand, node_2 node_3 as None.
            return Operator(operand, None, op)
        else:
            return self.parse_primary()

    def parse_primary(self):
        token = self.current()
        if token == '(':
            self.eat('(')
            node = self.parse_expression()
            if self.current() != ')':
                raise SyntaxError("Expected ')'")
            self.eat(')')
            return node
        elif re.match(r'\$?[A-Za-z_]\w*', token) or re.match(r'\d+', token):
            self.eat(token)
            return self.get_symbol(token)
        elif token == '@logic':
            self.eat('@logic')
            return Logic()
        else:
            raise SyntaxError(f"Unexpected token: {token}")


class BooleanModel:
    def __init__(self):
        self.nodes = {}
        self.variables = {}
        self.additional = []
        # R3.3.a rebuttal: which node of the source model covers each interface
        # role. Filled by make_generic(); None until it has been
        # called. It allows documenting the assignment without regenerating the
        # base pool (the information is otherwise lost in the renaming).
        self.interface_assignment = None

    def to_conjunctive_form(self):
        def recursive_to_conjunctive(node):
            if node is None:
                return node 
            if isinstance(node, Operator):
                if (node.operator=="*" or node.operator=="/"):
                    node.operator = "&"

                if (node.operator=="|" or node.operator=="+"):
                    #A or B => NOT (NOT A and NOT B)
                    # + simplify chains of NOT
                    A = recursive_to_conjunctive(node.node_1)
                    B = recursive_to_conjunctive(node.node_2)
                    new_node = Operator(#NOT
                        Operator( #AND
                            Operator( #NOT A
                                A, None, "!"
                            ),
                            Operator( #NOT B
                                B, None, "!"
                            ),
                            "&"
                        ),
                        None,
                        "!"
                    )
                    return new_node 
                elif (node.operator=="-"):
                    #A - B => A & !B
                    A = recursive_to_conjunctive(node.node_1)
                    B = recursive_to_conjunctive(node.node_2)
                    new_node = Operator( #AND
                        A,
                        Operator(B, None, "!"),
                        "&"
                    )
                    return new_node
                else:
                    node.node_1 = recursive_to_conjunctive(node.node_1)
                    node.node_2 = recursive_to_conjunctive(node.node_2)
                    return node
                
            elif isinstance(node, TernaryOperator):
                #A ? B : C == A & B | !A & C
                A = node.node_1
                B = node.node_2
                C = node.node_3
                new_node = Operator( #OR
                    Operator( #A and B
                        A, B, "&"
                    ),
                    Operator( #!A & C
                        Operator(A, None, "!"),
                        C,
                        "&"
                    ),
                    "|"
                ) 
                return recursive_to_conjunctive(new_node)

            elif isinstance(node, Logic) or isinstance(node, Symbol) or isinstance(node, Parameter) or isinstance(node, Node):
                return node
        def remove_not_chain(node):
            if node is None:
                return node 
            if isinstance(node, Operator):
                node.node_1 = remove_not_chain(node.node_1)
                node.node_2 = remove_not_chain(node.node_2)
                if (node.operator=="!"):
                    if (isinstance(node.node_1, Operator) and node.node_1.operator=="!"):
                        return node.node_1.node_1
                return node 
            elif isinstance(node, TernaryOperator):
                node.node_1 = remove_not_chain(node.node_1)
                node.node_2 = remove_not_chain(node.node_2)
                node.node_3 = remove_not_chain(node.node_3)
                return node 
            else:
                return node
            
        for name, node in self.nodes.items():
            if node.logic:
                node.logic = recursive_to_conjunctive(node.logic)
                node.logic = remove_not_chain(node.logic)
    
        #Goal: logic is flat sequence of ANDs and NOTs. No nested expressions inside NOT
        # E.g. A and B and not C ... is allowed. 
        # A and NOT (B and C) is not allowed
        created = dict()
        def recursive_clean(node):
            if isinstance(node, Operator):
                if node.operator=="!":
                    if isinstance(node.node_1, Operator):
                        name = node.node_1.__repr__()
                        if (name in created):
                            new_node = created[name]
                        else:
                            new_node = Node(name)
                            new_node.logic = recursive_clean(node.node_1)
                            created[name] = new_node
                        node.node_1 = new_node
                        return node
                    else:
                        return node
                else:
                    node.node_1 = recursive_clean(node.node_1)
                    node.node_2 = recursive_clean(node.node_2)
                    return node 
            return node 
        for name, node in self.nodes.items():
            if node.logic:
                node.logic = recursive_clean(node.logic)
        #Add new created nodes to self.nodes
        for name, node in created.items():
            if name not in self.nodes:
                self.nodes[name] = node

    def to_graph_matrix(self, shuffle_nodes=False):
        """Returns (matrix, names): the signed adjacency matrix (+1 activating,
        -1 inhibiting) and the list of node names in the same row/
        column order used to build it. The names are needed for the alignment by name
        required by DeltaCon (matrix[i][j] alone is not enough to know which
        real node index i is in a different model -- the index is only the
        declaration order in the .bnd, not a stable identifier)."""
        num_nodes = len(self.nodes.keys())
        nodes = list(self.nodes.items())
        if shuffle_nodes:
            np.random.shuffle(nodes)
        nodes_to_index = dict()
        for i, node in enumerate(nodes):
            nodes_to_index[node[1].name] = i
        matrix = np.zeros((num_nodes, num_nodes), dtype=int)

        def add_edge_recursive(node_index, logic, m=1):
            if isinstance(logic, Node):
                matrix[node_index][nodes_to_index[logic.name]] = m
            elif isinstance(logic, Operator):
                if (logic.operator == '&'):
                    add_edge_recursive(node_index, logic.node_1, m)
                    add_edge_recursive(node_index, logic.node_2, m)
                elif (logic.operator == "!"):
                    add_edge_recursive(node_index, logic.node_1, -m)
                else:
                    print(logic)
                    raise Exception("Graph not in conjunctive simplified form.")

        for name, node in nodes:
            node_index = nodes_to_index[name]
            add_edge_recursive(node_index, node.logic)
        return matrix, [name for name, _ in nodes]


    
    def import_from_bnd(self, bnd, cfg):
        #Parse node names
        for line in bnd.readlines():
            if line.startswith("node") or line.startswith("Node"):
                node_name = line.split()[1].replace(" ", "").replace("\n", "")
                self.nodes[node_name] = Node(node_name)
            #Map variables: a variable is in form $TEXT
            for word in line.split():
                match = re.search(r'\$[A-Za-z_]\w*', word)
                if match:
                    matched_value = match.group(0)
                    if matched_value not in self.variables:
                        self.variables[matched_value] = Parameter(matched_value)

        bnd.seek(0)
        current_node = None
        #Parse edges
        for line in bnd.readlines():
            if line.startswith("node") or line.startswith("Node"):
                node_name = line.split()[1].replace(" ", "").replace("\n", "")
                current_node = self.nodes[node_name]
            line = line.replace(" ", "").replace("\n", "").replace("\t","")
            if (line.startswith("logic")):
                current_node.logic = Parser(line.split("=")[1], self.nodes, self.variables).parse()
            elif (line.startswith("rate_up")):
                current_node.up = Parser(line.split("=")[1], self.nodes, self.variables).parse()
            elif (line.startswith("rate_down")):
                current_node.down = Parser(line.split("=")[1], self.nodes, self.variables).parse()
        
        #Parse config
        config_pattern = re.compile(
            r'^\s*(?:(?P<param>\$[A-Za-z_]\w*)|(?P<name>[A-Za-z_]\w*(?:\.istate)))\s*=\s*(?P<value>[^;]+?)\s*;\s*$'
        )           
        for line in cfg.readlines():
            line = line.replace(" ", "").replace("\n", "").replace("\t", "")
            if line.startswith("//") or len(line) == 0:
                continue
            # Remove trailing comment after ';'
            line = re.sub(r'(;)\s*//.*$', r'\1', line)
            match = config_pattern.match(line)
            if match:
                if match.group("param"):
                    # Process $PARAM = value;
                    variable = match.group("param")
                    value = match.group("value")
                    if (variable in self.variables):
                        self.variables[variable].value = value
                elif match.group("name"):
                    # Process NAME(.isstate) = value;
                    name = match.group("name").removesuffix(".istate")
                    value = match.group("value")
                    self.nodes[name].value = value
            else:
                self.additional.append(line)
            
    def export(self):
        export = ""
        for node_name, node in self.nodes.items():
            export += f"node {node_name}\n" + "{\n"
            if (node.logic):
                export += f"\tlogic = {node.logic.export()};\n"
            if (node.up is not None):
                export += f"\trate_up = {node.up.export()};\n"
            if (node.down is not None):
                export += f"\trate_down = {node.down.export()};\n"
            export += "}\n\n"
        return export
    
    def export_cfg(self):
        export = "//Nodes states:\n"
        for node_name, node in self.nodes.items():
            v = node.value
            if v is None:
                v = "0"
            export += f"{node_name}.istate = {v};\n"
        export += "\n//Parameters:\n"
        for variable_name, variable in self.variables.items():
            export += f"{variable_name} = {variable.value};\n"
        export += "\n//Additional variables:\n"
        for line in self.additional:
            export += f"{line}\n"
        return export

    def __repr__(self):
        nodes = " - ".join([f"{node_name}" for node_name, node in self.nodes.items()])
        variables = " - ".join([f"{variable_name}" for variable_name, variable in self.variables.items()])
        expressions = ""
        for node_name, node in self.nodes.items():
            expressions += f"{node_name}:\n"
            expressions += f"\tLogic: {node.logic}\n"
            expressions += f"\tUp: {node.up}\n"
            expressions += f"\tDown: {node.down}\n"
        return f"""Model:\n{nodes}\n{variables}\n{expressions}"""

    # Interface role -> already existing node names that can cover it.
    # The first name found in the model is reused and renamed to the
    # canonical name (the key); if none is present, a random node is renamed.
    #
    # The alias "TNF" for the input: if the source model already has a TNF node
    # (tnf_cell_fate), it must be the one that gets the input_sub role, not a
    # random node. The mapping in PhysiCell_settings.xml injects the TNF
    # substrate directly into the input_sub node (no rename at run time).
    INTERFACE_ALIASES = {
        "input_sub": ["input_sub", "TNF"],
        "Survival":  ["Survival"],
        "Apoptosis": ["Apoptosis"],
        "NonACD":    ["NonACD"],
    }

    def make_generic(self, assignment=None):
        # Assign the standard interface: 1 input (input_sub) + 3 outputs (Survival, Apoptosis, NonACD).
        # Reuse an existing node with the target name (or one of its aliases) if present;
        # otherwise rename a random node.
        #
        # assignment (change two-level-signature-clustering): dict role -> name
        # of the source node, already drawn by the caller with its own
        # seeded generator (selection_candidates.py). With assignment=None the
        # behaviour is the previous one (draw with np.random). Reused roles
        # (name or alias already present) stay reused in any case:
        # the assignment must report them equal, otherwise it is an error.
        interface_names = list(BooleanModel.INTERFACE_ALIASES.keys())
        # No reserved name can be drawn at random for another role,
        # otherwise a role processed earlier could consume the node that
        # a role processed later needs.
        reserved = {n for names in BooleanModel.INTERFACE_ALIASES.values() for n in names}
        self.interface_assignment = {}
        for target in interface_names:
            existing = next(
                (self.nodes[name] for name in BooleanModel.INTERFACE_ALIASES[target] if name in self.nodes),
                None
            )
            if existing is not None:
                node = existing                                 # reuse existing node (target name or alias)
                if assignment is not None and assignment[target] != node.name:
                    raise ValueError(f"assignment[{target!r}] = {assignment[target]!r}, but the model "
                                     f"already has {node.name!r} for that role")
            elif assignment is not None:
                name = assignment[target]
                if name in reserved or name not in self.nodes:
                    raise ValueError(f"assignment[{target!r}] = {name!r} is not a free node of the model")
                node = self.nodes[name]
            else:
                candidates = [n for n in self.nodes.values() if n.name not in reserved]
                node = np.random.choice(candidates)             # otherwise pick a random unused node
            self.interface_assignment[target] = {
                "source_node": node.name,                       # name in the source model, before the renaming
                "reused": existing is not None,                 # False = node chosen at random, without biological meaning
            }
            if node.name != target:
                del self.nodes[node.name]
                node.name = target
                self.nodes[target] = node
            if target == "input_sub":
                node.logic = node                               # input is a free/controllable node

        # MaBoSS run parameters written in the .cfg. Under PhysiBoSS they matter
        # little: max_time is overwritten at every update with
        # intracellular_dt/scaling (maboss_network.cpp:127) and time_tick, with
        # discrete_time=0, is only the time grid of the distributions
        # of the MaBoSS batch run, which PhysiBoSS does not use (we only need the
        # final state of the trajectory). Left at the MaBoSS default (0.5)
        # instead of 0.01 because it is not a choice.
        self.additional = [
            "sample_count=1;",
            "max_time=1;",
            "time_tick=0.5;",
            "discrete_time=0;",
            "use_physrandgen=FALSE;",
            "seed_pseudorandom=37;",
            "thread_count=1;",
            "statdist_traj_count=1;",
            "statdist_cluster_threshold=0.8;",
            "display_traj=TRUE;"
        ]


    #Randomize one parameter
    def randomize_parameter(self):
        parameter = np.random.choice(list(self.variables.values()))
        parameter.value = np.random.uniform(0, 1)

    #Add something to the logic of a node
    def add_input_to_logic(self, input_node=None):
        nodes_with_logic = list(filter(lambda node: node.logic is not None, self.nodes.values()))
        if (len(nodes_with_logic) == 0):
            return
        while(True):
            candidate_node = np.random.choice(nodes_with_logic)
            if (candidate_node != input_node):
                break 
        if input_node is None:
            input_node = candidate_node
            while(input_node == candidate_node):
                input_node = np.random.choice(list(self.nodes.values()))
        candidate_node.logic = Operator(input_node, candidate_node.logic, np.random.choice(['&', '|', '+', '-', '*', '/']))

    def randomize_node_logic(self):
        nodes_with_logic = list(filter(lambda node: node.logic is not None, self.nodes.values()))
        if (len(nodes_with_logic) == 0):
            return
        candidate_node = np.random.choice(nodes_with_logic)
        logic_length = np.random.randint(3, len(self.nodes)//2)
        inputs = np.random.choice(list(self.nodes.values()), logic_length, replace=False)
        logic = Operator(inputs[0], inputs[1], np.random.choice(['&', '|', '+', '-', '*', '/'])) 
        for i in inputs[2:]:
            logic = Operator(i, logic, np.random.choice(['&', '|', '+', '-', '*', '/']))
            if (np.random.choice([True, False, False, False])):
                logic = Operator(logic, None, '!')
        candidate_node.logic = logic

    def add_new_node(self):
        node_name = f"NODE_{len(self.nodes)}"
        new_node = Node(node_name)
        new_node.up = TernaryOperator(Logic(), Symbol("1"), Symbol("0"))
        new_node.down = TernaryOperator(Logic(), Symbol("0"), Symbol("1"))
        logic_length = np.random.randint(3, len(self.nodes)//2)
        inputs = np.random.choice(list(self.nodes.values()), logic_length, replace=False)
        inputs = [i for i in inputs if i != new_node]
        logic = Operator(inputs[0], inputs[1], np.random.choice(['&', '|', '+', '-', '*', '/'])) 
        for i in inputs[2:]:
            logic = Operator(i, logic, np.random.choice(['&', '|', '+', '-', '*', '/']))
            if (np.random.choice([True, False, False, False])):
                logic = Operator(logic, None, '!')
        new_node.logic = logic 
        add_to_nodes = np.random.randint(1, len(self.nodes)//4)
        new_node.value = np.random.choice(['0', '1'])
        self.nodes[node_name] = new_node
        for _ in range(add_to_nodes):
            self.add_input_to_logic(new_node)
        

    #Extract two random nodes. Switch the logic blocks of them
    def switch_nodes_logic(self):
        nodes_with_logic = list(filter(lambda node: node.logic is not None, self.nodes.values()))
        if (len(nodes_with_logic) < 2):
            return
        node_a, node_b = np.random.choice(nodes_with_logic, 2, replace=False)
        node_a.logic, node_b.logic = node_b.logic, node_a.logic

    #Take one random operator from one random node, replace it with another operator
    def replace_logical_operator(self):
        import sys
        nodes_with_logic = list(filter(lambda node: node.logic is not None, self.nodes.values()))
        if (len(nodes_with_logic) == 0):
            return
        node = np.random.choice(nodes_with_logic)
        operators = node.logic.get_all_children([Operator])
        operators = [o for o in operators if o.node_2 is not None]
        if (len(operators) == 0):
            return
        operator = np.random.choice(operators)
        operator.mutate_operator()

    #Take a random node, take a random node inside its logic, replace it with another node
    def replace_node_inside_logic(self):
        nodes_with_logic = list(filter(lambda node: node.logic is not None, self.nodes.values()))
        if (len(nodes_with_logic) < 2):
            return
        node, new_child = np.random.choice(nodes_with_logic, 2, replace=True)
        base_nodes = node.logic.get_all_children([TernaryOperator, Operator])
        if (len(base_nodes) == 0):
            return
        base_node = np.random.choice(base_nodes)
        base_node.replace_child(new_child)

    #Take a random node, take a part of its logic, negate it
    def negate_subexpression(self):
        nodes_with_logic = list(filter(lambda node: node.logic is not None, self.nodes.values()))
        if (len(nodes_with_logic) == 0):
            return
        node = np.random.choice(nodes_with_logic)
        nodes_with_children = node.logic.get_all_children([Operator, TernaryOperator])
        if (len(nodes_with_children) == 0):
            return
        candidate = np.random.choice(nodes_with_children)
        def negate(node):
            if (isinstance(node, Operator)) and node.operator == '!':
                return node.node_1
            return Operator(node, None, '!')
        if (isinstance(candidate, Operator)):
            if (candidate.node_2 is None or np.random.choice([True, False])):
                candidate.node_1 = negate(candidate.node_1) 
            else:
                candidate.node_2 = negate(candidate.node_2)
        elif (isinstance(candidate, TernaryOperator)):
            replace = np.random.choice([0,1,2])
            if (replace == 0):
                candidate.node_1 = negate(candidate.node_1)
            elif (replace == 1):
                candidate.node_2 = negate(candidate.node_2)
            else:
                candidate.node_3 = negate(candidate.node_3)
        

# ---------------------------------------------------------------------------
# Reachability (change two-level-signature-clustering, spec
# structural-candidate-filter). Regulatory graph: edge X -> Y if the name of X
# appears in the logic or in the rates of Y. Names are read from the exported text,
# like the script used for the counts on Notion, excluding the
# tokens preceded by '$' (parameters) or '@' (@logic). No self-loops: a
# node reaches itself anyway by definition.
# ---------------------------------------------------------------------------

OUTPUT_ROLES = ("Survival", "Apoptosis", "NonACD")
INPUT_ROLE = "input_sub"
_NAME_TOKEN = re.compile(r"(?<![\$@\w])[A-Za-z_]\w*")


def regulatory_edges(model):
    """{X: set of the Y such that X appears in the rule (logic, rate_up, rate_down) of Y}."""
    names = set(model.nodes)
    out = {n: set() for n in names}
    for y, node in model.nodes.items():
        text = " ".join(e.export() for e in (node.logic, node.up, node.down) if e is not None)
        for x in set(_NAME_TOKEN.findall(text)) & names:
            if x != y:
                out[x].add(y)
    return out


def reachable_from(edges, source):
    """Nodes reached from source, source included."""
    seen, stack = {source}, [source]
    while stack:
        for w in edges[stack.pop()]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return seen


def reached_outputs(model, edges=None, input_name=INPUT_ROLE, outputs=OUTPUT_ROLES):
    """O(G): the output nodes reached from the input."""
    edges = edges if edges is not None else regulatory_edges(model)
    return set(outputs) & reachable_from(edges, input_name)


def input_path(model, edges=None, input_name=INPUT_ROLE, outputs=OUTPUT_ROLES):
    """P(G): nodes reached from the input that reach at least one output."""
    edges = edges if edges is not None else regulatory_edges(model)
    forward = reachable_from(edges, input_name)
    reverse = {n: set() for n in edges}
    for x, ys in edges.items():
        for y in ys:
            reverse[y].add(x)
    backward = set()
    for o in outputs:
        if o in reverse:
            backward |= reachable_from(reverse, o)
    return forward & backward


# ---------------------------------------------------------------------------
# LOGICAL comparison of the rules (change budget-batch-maxmin-selection, spec
# structural-candidate-filter): used for the MUTANTS (duplicates, V_mod, logical
# graph). Interfaces stay on the textual comparison (regulatory_edges).
#
# MaBoSS semantics (BooleanNetwork.h: Add/Sub/Mul/Div in double; And/Or/Xor
# take (bool) of each side and give 0 or 1; Not gives !(bool)): a value is true if
# it is different from zero, NaN and infinities included (in C++ (bool)NaN is true, like
# bool(float('nan')) in Python). Division by zero gives +-inf, 0/0 gives NaN.
# The export is fully parenthesised, so MaBoSS reads the same tree that
# we evaluate here. Parameters ($...) are constants at their value in the model.
# ---------------------------------------------------------------------------

import hashlib as _hashlib
import itertools as _itertools
import json as _json
import math as _math

CANON_MAX_VARS = 16          # above this, the rule of that node is compared as text (counted)


class _CanonError(Exception):
    """The rule cannot be evaluated (unknown symbol, parameter without value...)."""


def _div(a, b):
    if b != 0:
        return a / b
    if a == 0 or _math.isnan(a):
        return float("nan")
    return _math.copysign(float("inf"), a) * _math.copysign(1.0, b)


def eval_logic(expr, values):
    """Value (float) of the expression with the nodes at `values` {name: 0/1}, MaBoSS semantics."""
    if isinstance(expr, Node):
        if expr.replaced is not None:
            return eval_logic(expr.replaced, values)
        if expr.name not in values:
            raise _CanonError(f"node {expr.name} without a value")
        return float(values[expr.name])
    if isinstance(expr, Parameter):
        try:
            return float(expr.value)
        except (TypeError, ValueError):
            raise _CanonError(f"parameter {expr.name} = {expr.value!r} is not a number")
    if isinstance(expr, Symbol):
        try:
            return float(expr.name)
        except ValueError:
            raise _CanonError(f"unknown symbol {expr.name}")
    if isinstance(expr, TernaryOperator):
        return eval_logic(expr.node_2 if bool(eval_logic(expr.node_1, values)) else expr.node_3, values)
    if isinstance(expr, Operator):
        a = eval_logic(expr.node_1, values)
        if expr.node_2 is None:
            if expr.operator == "!":
                return float(not bool(a))
            raise _CanonError(f"unary operator {expr.operator}")
        b = eval_logic(expr.node_2, values)
        op = expr.operator
        if op == "&":
            return float(bool(a) and bool(b))
        if op == "|":
            return float(bool(a) or bool(b))
        if op == "^":
            return float(bool(a) != bool(b))
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return _div(a, b)
        raise _CanonError(f"operator {op}")
    raise _CanonError(f"cannot evaluate {type(expr).__name__}")


def _logic_nodes(expr):
    """Names of the nodes that appear in the logic (sorted)."""
    found = set()

    def walk(e):
        if e is None:
            return
        if isinstance(e, Node):
            if e.replaced is not None:
                walk(e.replaced)
            else:
                found.add(e.name)
        elif isinstance(e, (Operator, TernaryOperator)):
            for c in e.get_children():
                walk(c)
    walk(expr)
    return sorted(found)


def node_canon(model, name, max_vars=None):
    """(canonical form, fallback) of the node `name`.

    Canonical form = (sorted essential variables, truth table over them as a
    string of 0/1 in binary order, text of the rates). Two rules with the same logical
    function have the same form, however they are written. If the variables are more than
    max_vars or the rule cannot be evaluated, it falls back to the text (fallback = True)."""
    max_vars = CANON_MAX_VARS if max_vars is None else max_vars
    node = model.nodes[name]
    rates = tuple(e.export() if e is not None else None for e in (node.up, node.down))
    if node.logic is None:
        return (("NONE",), rates), False
    vars_ = _logic_nodes(node.logic)
    if len(vars_) > max_vars:
        return (("TEXT", node.logic.export()), rates), True
    try:
        table = {}
        for bits in _itertools.product((0, 1), repeat=len(vars_)):
            table[bits] = bool(eval_logic(node.logic, dict(zip(vars_, bits))))
    except _CanonError:
        return (("TEXT", node.logic.export()), rates), True
    essential = []
    for i, v in enumerate(vars_):
        if any(table[b] != table[b[:i] + (1 - b[i],) + b[i + 1:]] for b in table if b[i] == 0):
            essential.append(i)
    ess_names = tuple(vars_[i] for i in essential)
    out = []
    for bits in _itertools.product((0, 1), repeat=len(essential)):
        full = [0] * len(vars_)
        for i, bit in zip(essential, bits):
            full[i] = bit
        out.append("1" if table[tuple(full)] else "0")
    return (("FUNC", ess_names, "".join(out)), rates), False


def logical_edges(model, max_vars=None, rules=None):
    """LOGICAL graph: X -> Y if X is an essential variable of the logic of Y or appears in the
    rates of Y (like regulatory_edges, without self-loops). With the fallback all the
    nodes of the logic text are used, as in the textual graph. rules: the canonical forms already
    computed (canon_rules), to avoid recomputing them."""
    names = set(model.nodes)
    out = {n: set() for n in names}
    for y, node in model.nodes.items():
        canon = rules[y] if rules is not None else node_canon(model, y, max_vars)[0]
        logic_part = canon[0]
        if logic_part[0] == "FUNC":
            srcs = set(logic_part[1])
        elif node.logic is not None:
            srcs = set(_NAME_TOKEN.findall(node.logic.export())) & names
        else:
            srcs = set()
        rate_text = " ".join(e.export() for e in (node.up, node.down) if e is not None)
        srcs |= set(_NAME_TOKEN.findall(rate_text)) & names
        for x in srcs:
            if x != y:
                out[x].add(y)
    return out


def canon_rules(model, max_vars=None):
    """{node: canonical form} and number of nodes that fell back to the text."""
    rules, n_fallback = {}, 0
    for name in model.nodes:
        canon, fallback = node_canon(model, name, max_vars)
        rules[name] = canon
        n_fallback += fallback
    return rules, n_fallback


def canon_hash(model, max_vars=None, rules=None):
    """(hash, nodes in fallback): equal for two logically equal models (same nodes,
    same canonical form of every node, same initial states, same parameters).
    rules: (canonical forms, fallback) already computed by canon_rules."""
    rules, n_fallback = rules if rules is not None else canon_rules(model, max_vars)
    items = sorted((name, _json.dumps(rules[name]), str(model.nodes[name].value)) for name in rules)
    params = sorted((k, str(v.value)) for k, v in model.variables.items())
    return _hashlib.sha256(_json.dumps([items, params]).encode()).hexdigest(), n_fallback


def save_to_file(model, filename):
    with open(f"{filename}.bnd", 'w') as file:
        file.write(model.export())
    with open(f"{filename}.cfg", 'w') as file:
        file.write(model.export_cfg())



# ---------------------------------------------------------------------------
# Mutation operators. Moved here from create_boolean_variants.py (change
# repo-cleanup-src-data-output) without modifications: same calls to
# np.random.choice, hence same sequence of mutations for the same state
# of np.random. MUTATION_P is a MODULE variable: whoever uses mutate() must
# set boolean_model_mutation.MUTATION_P (a "from ... import *" followed
# by a local assignment does NOT change it here).
# ---------------------------------------------------------------------------

# Global variable for mutation probabilities (set via command line)
MUTATION_P = None

MUTATION_TYPES = [
    "switch_nodes_logic",
    "replace_logical_operator",
    "replace_node_inside_logic",
    "negate_subexpression",
    "add_input_to_logic",
    "add_new_node",
    "randomize_node_logic",
    "randomize_parameter",
]

def mutate(file, temp_dir, N_ITER, created_nodes=0, max_created_nodes=45):
    n_added = 0
    mutation_counts = {t: 0 for t in MUTATION_TYPES}
    print(f"Mutating {file}")
    with open(f"{file}.bnd", 'r') as bnd_file:
        with open(f"{file}.cfg", 'r') as cfg_file:
            boolean_model = BooleanModel()
            boolean_model.import_from_bnd(bnd_file, cfg_file)
            for _ in range(N_ITER):
                operation = np.random.choice(
                    [boolean_model.switch_nodes_logic, boolean_model.replace_logical_operator,
                        boolean_model.replace_node_inside_logic, boolean_model.negate_subexpression,
                        boolean_model.add_input_to_logic, boolean_model.add_new_node, boolean_model.randomize_node_logic,
                        boolean_model.randomize_parameter],
                    p=MUTATION_P)
                if operation == boolean_model.add_new_node:
                    if created_nodes+n_added >= max_created_nodes:
                        continue
                    n_added += 1
                operation()
                mutation_counts[operation.__name__] += 1
            save_to_file(boolean_model, temp_dir + "/tmp_boolean_model")
    return n_added, mutation_counts

