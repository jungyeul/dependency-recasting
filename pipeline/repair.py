"""Deterministic repair rules for unconstrained decodes."""
import copy
from collections import Counter, deque

from nltk.tree import Tree

PUNCT_POS = {".", ",", ":", "PUNCT", "``", "''", "-LRB-", "-RRB-", "#", "$"}


def check_illformed(subtree):
    heads = [child for child in subtree if isinstance(child[0], str)]
    if len(heads) != 1:
        return True
    for child in subtree:
        if not isinstance(child[0], str):
            if check_illformed(child):
                return True
    return False


def fix_illformed(tree):

    def _assign_parents(tree, parent=None):
        """
        Recursively assign _parent and _index attributes to each node.
        This allows bottom-up updates without external tree maps.
        """
        tree._parent = parent
        for i, child in enumerate(tree):
            if isinstance(child, Tree):
                child._index = i
                _assign_parents(child, tree)

    def _build_tree(original_child, updated_child):
        """
        Rebuild tree upward by replacing original_child with updated_child.
        Uses parent pointers instead of id() maps.
        """
        parent = getattr(original_child, "_parent", None)

        # reached root
        if parent is None or parent.label() == "TOP":
            return updated_child

        index = getattr(original_child, "_index", None)
        if index is None:
            raise ValueError("Child index not found.")

        # rebuild parent and propagate upward
        updated_parent = parent.copy()
        updated_parent.remove(original_child)
        updated_parent.insert(index, updated_child)
        _assign_parents(updated_parent, parent._parent)  # reassign links
        return _build_tree(parent, updated_parent)

    def _find_shallowest_leaf(tree):
        """Return the shallowest leaf-containing subtree."""
        queue = deque([(tree, 0)])                                                                      # (node, depth)
        while queue:
            branch, depth = queue.popleft()
            if isinstance(branch, Tree):
                if any(isinstance(c, str) for c in branch):
                    return branch, depth + 1
                for child in branch:
                    queue.append((child, depth + 1))

        return None, None

    def _unwrap_chosen_branch(tree, depth, children, layers_unwrapped):

        if layers_unwrapped == depth-1:
            children.append(tree)
            return children
        else:
            layers_unwrapped += 1
            for t in tree:
                _unwrap_chosen_branch(t, depth, children, layers_unwrapped)
        return children

    def _select_head(subtree):
        heads = []
        head_chosen = None
        wrong_heads_2b_lowered = []

        heads = [child for child in subtree if isinstance(child, Tree) and isinstance(child[0], str)] # added isinstance(child, Tree) to handle edge cases

        if len(heads) > 1:
            head_chosen = heads[-2] if heads[-1].label() == "punct" else heads[-1]
            wrong_heads_2b_lowered = [head for head in heads if id(head) != id(head_chosen)]          # use id to refer the unique object
        elif len(heads) == 0:
            head_chosen = subtree[-2] if subtree[-1].label() == "punct" else subtree[-1]

        return head_chosen, wrong_heads_2b_lowered

    def _lift_chosen_head(chosen_branch, subtree):

        _, depth = _find_shallowest_leaf(chosen_branch)
        unwrapped_chosen_branch = _unwrap_chosen_branch(chosen_branch, depth, [], 0)
        branch_idx = chosen_branch._index

        updated_subtree = subtree.copy()
        updated_subtree.remove(chosen_branch)
        for offset, child in enumerate(unwrapped_chosen_branch):
            updated_subtree.insert(branch_idx+offset, child)
        return updated_subtree

    _assign_parents(tree)
    queue = deque([tree]) # `tree` only refer to the entire tree here

    while queue:
    # for i in range(2):

        updated_subtree = None # reset updated subtree
        subtree = queue.popleft()

        chosen_branch, wrong_heads_2b_lowered = _select_head(subtree)


        # update current tree
        # step 1: record the original positions
        # step 2: remove the subtree
        # step 3: attach the branches back
        # step 4: reset
        if chosen_branch:
            # Case 1: Mutiple heads
            if wrong_heads_2b_lowered:
                for wrong_head in wrong_heads_2b_lowered:
                    tree = _build_tree(wrong_head, Tree("dummy", [wrong_head]))
                    _assign_parents(tree)
            # Case 2: No heeads
            else:
                updated_subtree = _lift_chosen_head(chosen_branch, subtree)
                chosen_branch, wrong_heads_2b_lowered = _select_head(updated_subtree)
                if wrong_heads_2b_lowered:
                    for wrong_head in wrong_heads_2b_lowered:
                        idx = updated_subtree.index(wrong_head)
                        updated_subtree.remove(wrong_head)
                        updated_subtree.insert(idx, Tree("dummy", [wrong_head]))
                tree = _build_tree(subtree, updated_subtree)
                _assign_parents(tree)
            chosen_branch = None
            wrong_heads_2b_lowered = []

        subtree_for_queuing = updated_subtree if updated_subtree else subtree

        for child in list(subtree_for_queuing):
            if not isinstance(child[0], str):
                queue.append(child)
    # print(tree)
    return tree


def is_pos(node):
    return isinstance(node, Tree) and len(node) == 1 and isinstance(node[0], str)


def robust_fix(body):
    """Fallback for canonical-fixer edge cases; retain every leaf and its order."""
    actions = Counter()

    def repair(node):
        if not isinstance(node, Tree) or is_pos(node):
            raise ValueError("expected a dependency projection")
        children = [copy.deepcopy(child) if is_pos(child) else repair(child) for child in node]
        direct = [i for i, child in enumerate(children) if is_pos(child)]
        if len(direct) > 1:
            ordinary = [i for i in direct if children[i].label() not in PUNCT_POS]
            chosen = (ordinary or direct)[-1]
            children = [Tree("UA", [child]) if i in direct and i != chosen else child
                        for i, child in enumerate(children)]
            actions["wrapped_surplus_head"] += len(direct) - 1
        elif not direct:
            if not children:
                raise ValueError("empty projection")
            ordinary = [i for i, child in enumerate(children) if child.label() != "punct"]
            chosen = (ordinary or list(range(len(children))))[-1]
            children[chosen:chosen + 1] = list(children[chosen])
            actions["promoted_head_projection"] += 1
        result = Tree(node.label(), children)
        if sum(is_pos(child) for child in result) != 1:
            raise ValueError("manual fixing did not establish one direct lexical head")
        return result

    return repair(body), dict(actions)
