#    Copyright (C) 2004-2015 by
#    Aric Hagberg <hagberg@lanl.gov>
#    Dan Schult <dschult@colgate.edu>
#    Pieter Swart <swart@lanl.gov>
#    All rights reserved.
#    BSD license.

"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from collections import deque
from heapq import heappush, heappop
from itertools import count
import networkx as nx
import numpy as np
import math as m

# from memory_profiler import profile


# @profile
def single_source_dijkstra_tdep(Dtau, G, source, weight, target=None, cutoff=None):
    """Compute shortest paths and lengths in a weighted graph G.

    Uses Dijkstra's algorithm for shortest paths.

    Parameters
    ----------
    G : NetworkX graph

    source : node label
       Starting node for path

    target : node label, optional
       Ending node for path

    cutoff : integer or float, optional
       Depth to stop the search. Only paths of length <= cutoff are returned.

    Returns
    -------
    distance,path : dictionaries
       Returns a tuple of two dictionaries keyed by node.
       The first dictionary stores distance from the source.
       The second stores the path from the source to that node.


    Examples
    --------
    >>> G=nx.path_graph(5)
    >>> length,path=nx.single_source_dijkstra(G,0)
    >>> print(length[4])
    4
    >>> print(length)
    {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    >>> path[4]
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    Based on the Python cookbook recipe (119466) at
    http://aspn.activestate.com/ASPN/Cookbook/Python/Recipe/119466

    This algorithm is not guaranteed to work if edge weights
    are negative or are floating point numbers
    (overflows and roundoff errors can cause problems).

    See Also
    --------
    single_source_dijkstra_path()
    single_source_dijkstra_path_length()
    """
    if source == target:
        return ({source: 0}, {source: [source]})

    get_weight_tdep = lambda u, v, data: data.get(weight, 1)

    paths = {source: [source]}  # dictionary of paths
    return _dijkstra_tdep(Dtau, G, source, get_weight_tdep, weight, paths=paths, cutoff=cutoff,
                     target=target)


def _dijkstra_tdep(Dtau, G, source, get_weight_tdep, weight, pred=None, paths=None, cutoff=None,
              target=None):
    """Implementation of Dijkstra's algorithm

    Parameters
    ----------
    G : NetworkX graph

    source : node label
       Starting node for path

    get_weight: function
        Function for getting edge weight

    pred: list, optional(default=None)
        List of predecessors of a node

    paths: dict, optional (default=None)
        Path from the source to a target node.

    target : node label, optional
       Ending node for path

    cutoff : integer or float, optional
       Depth to stop the search. Only paths of length <= cutoff are returned.

    Returns
    -------
    distance,path : dictionaries
       Returns a tuple of two dictionaries keyed by node.
       The first dictionary stores distance from the source.
       The second stores the path from the source to that node.

    pred,distance : dictionaries
       Returns two dictionaries representing a list of predecessors
       of a node and the distance to each node.

    distance : dictionary
       Dictionary of shortest lengths keyed by target.
    """
    G_succ = G.succ  # if G.is_directed() else G.adj

    push = heappush
    pop = heappop
    costs = {}  # dictionary of permanent node labels
    seen = {source: 0}
    c = count()
    fringe = []  # use heapq with (distance,label) tuples
    push(fringe, (0, next(c), source))
    e = list(G.edges(data=True))[0]

    next2target = list(G.neighbors(target))
    # max num of timestamps
    maxNtau = len(G[e[0]][e[1]][0][weight]) - 1
    # visited = []
    # visited_cost = []
    # check = []
    # label = []
    # steps = [0]
    # stepsCount = 0
    # folder = '~/Desktop/bugTest/%s/' % weight
    # filename = folder + 'visitedNodes.npz'
    # import os
    # os.makedirs(folder, exist_ok=True)

    while fringe:
        (d, _, v) = pop(fringe)
        G.nodes[v]['use'] = 1
        if v in costs:
            continue  # already searched this node.
        # visited = visited + [v]
        # visited_cost = visited_cost + [d]
        costs[v] = d
        if v == target and all(elem in seen for elem in next2target):
            break
        if np.isnan(d):
            kList.append((v, np.inf))
        else:
            # assign t_idx checking for persistance hypotesis
            if weight == 'time':
                t_idx = min(maxNtau, int(d // Dtau))  # maxNtau implies use of persistance hypotesis
                # t_idx = min(maxNtau, int(round(d / Dtau)))
                # l_idx = int(np.floor(d / Dtau))
            else:  # This branch allows to manage edge weights different from edge delay
                time = 0
                t_idx = 0
                for head, tail in zip(paths[v][:-1], paths[v][1:]):
                    time = time + G.get_edge_data(head, tail)[0].get('time')[t_idx]
                    t_idx = min(maxNtau, int(time // Dtau))
                    # t_idx = min(maxNtau, int(round(time/Dtau)))
            # list of tuples: ( successor, edge_weight )
            kList = []
            for item in G_succ[v].items():
                u = item[0]
                cost = item[1]
                kList.append((u, cost[0].get(weight)[t_idx]))

        for item in kList:
            u = item[0]
            cost = item[1]

            if cost is None:
                continue
            vu_cost = costs[v] + cost

            if np.isnan(vu_cost):
                continue

            # if u not in seen or vu_cost < seen[u]:
            #    stepsCount = stepsCount + 1
            #    check = check + [u]
            #    label = label + [vu_cost]

            if u not in seen or vu_cost < seen[u]:
                seen[u] = vu_cost
                push(fringe, (vu_cost, next(c), u))
                if paths is not None:
                    paths[u] = paths[v] + [u]
                if pred is not None:
                    pred[u] = [v]
            elif vu_cost == seen[u]:
                if pred is not None:
                    pred[u].append(v)
        # steps = steps + [stepsCount]

    # np.savez(filename, visited_nodes=visited, visited_cost=visited_cost, label=label, check=check, steps=steps)

    # import pandas as pd
    # data_out = []
    # for nodeID in paths[target]:
    #     data_out = data_out + [[nodeID, costs[nodeID]]]
    #     # print('%s: %s' % (nodeID, costs[nodeID]))
    # df = pd.DataFrame(data_out, columns=['nodeID', weight])
    # df.to_csv('~/Desktop/bugTest/output/%s.csv' % weight, index=False)

    if paths is not None:
        return costs, paths
    if pred is not None:
        return pred, costs

    return costs


def bellman_ford_tdep(G, source, weight='weight'):
    #if source not in G:
        #raise KeyError("Node %s is not found in the graph" % source)

    #for u, v, attr in G.selfloop_edges(data=True):
        #if attr.get(weight, 1) < 0:
            #raise nx.NetworkXUnbounded("Negative cost cycle detected.")

    dist = {source: 0}
    pred = {source: None}

    if len(G) == 1:
        return pred, dist

    return _bellman_ford_relaxation_tdep(G, pred, dist, [source], weight)    


def _bellman_ford_relaxation_tdep(G, pred, dist, source, weight):
    """Relaxation loop for Bellman Ford algorithm

    Parameters
    ----------
    G : NetworkX graph

    pred: dict
        Keyed by node to predecessor in the path

    dist: dict
        Keyed by node to the distance from the source

    source: list
        List of source nodes

    weight: string
       Edge data key corresponding to the edge weight

    Returns
    -------
    Returns two dictionaries keyed by node to predecessor in the
       path and to the distance from the source respectively.

    Raises
    ------
    NetworkXUnbounded
       If the (di)graph contains a negative cost (di)cycle, the
       algorithm raises an exception to indicate the presence of the
       negative cost (di)cycle.  Note: any negative weight edge in an
       undirected graph is a negative cost cycle
    """
    #if G.is_multigraph():
        #def get_weight(edge_dict):
            #return min(eattr.get(weight, 1) for eattr in edge_dict.values())
    #else:
        #def get_weight(edge_dict):
            #return edge_dict.get(weight, 1)

    G_succ = G.succ #if G.is_directed() else G.adj
    inf = float('inf')
    n = len(G)

    count = {}
    q = deque(source)
    in_q = set(source)
    e = G.edges()[0]
    maxNtau = len(G.get_edge_data(e[0],e[1]).keys())-1
    Dtau = 1
    while q:
        u = q.popleft()
        G.node[u]['use'] = 1
        in_q.remove(u)
        # Skip relaxations if the predecessor of u is in the queue.
        if pred[u] not in in_q:
            dist_u = dist[u]
            l_idx= min( maxNtau, m.floor(dist_u/Dtau) )
        
            kList = []
            for item in G_succ[u].items():
                kList.append((item[0], item[1].get(l_idx).get('weight'))) 

            for item in kList:
                v=item[0]
                cost=item[1]#.get(l_idx).get('weight')   
                dist_v = dist_u + cost
                if dist_v < dist.get(v, inf):
                    if v not in in_q:
                        q.append(v)
                        in_q.add(v)
                        count_v = count.get(v, 0) + 1
                        #if count_v == n:
                            #raise nx.NetworkXUnbounded(
                                #"Negative cost cycle detected.")
                        count[v] = count_v
                    dist[v] = dist_v
                    pred[v] = u

    return pred, dist


def goldberg_radzik_tdep(G, source, weight='weight'):
    """Compute shortest path lengths and predecessors on shortest paths
    in weighted graphs.

    The algorithm has a running time of O(mn) where n is the number of
    nodes and m is the number of edges.  It is slower than Dijkstra but
    can handle negative edge weights.

    Parameters
    ----------
    G : NetworkX graph
       The algorithm works for all types of graphs, including directed
       graphs and multigraphs.

    source: node label
       Starting node for path

    weight: string, optional (default='weight')
       Edge data key corresponding to the edge weight

    Returns
    -------
    pred, dist : dictionaries
       Returns two dictionaries keyed by node to predecessor in the
       path and to the distance from the source respectively.

    Raises
    ------
    NetworkXUnbounded
       If the (di)graph contains a negative cost (di)cycle, the
       algorithm raises an exception to indicate the presence of the
       negative cost (di)cycle.  Note: any negative weight edge in an
       undirected graph is a negative cost cycle.

    Examples
    --------
    >>> import networkx as nx
    >>> G = nx.path_graph(5, create_using = nx.DiGraph())
    >>> pred, dist = nx.goldberg_radzik(G, 0)
    >>> sorted(pred.items())
    [(0, None), (1, 0), (2, 1), (3, 2), (4, 3)]
    >>> sorted(dist.items())
    [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    >>> from nose.tools import assert_raises
    >>> G = nx.cycle_graph(5, create_using = nx.DiGraph())
    >>> G[1][2]['weight'] = -7
    >>> assert_raises(nx.NetworkXUnbounded, nx.goldberg_radzik, G, 0)

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    The dictionaries returned only have keys for nodes reachable from
    the source.

    In the case where the (di)graph is not connected, if a component
    not containing the source contains a negative cost (di)cycle, it
    will not be detected.

    """
    #if source not in G:
        #raise KeyError("Node %s is not found in the graph" % source)

    #for u, v, attr in G.selfloop_edges(data=True):
        #if attr.get(weight, 1) < 0:
            #raise nx.NetworkXUnbounded("Negative cost cycle detected.")

    if len(G) == 1:
        return {source: None}, {source: 0}

    #if G.is_multigraph():
        #def get_weight(edge_dict):
            #return min(attr.get(weight, 1) for attr in edge_dict.values())
    #else:
        #def get_weight(edge_dict):
            #return edge_dict.get(weight, 1)
    def get_weight(edge_dict, k):
        return edge_dict.get(k).get(weight, 1)
    G_succ = G.succ
    #if G.is_directed():
        #G_succ = G.succ
    #else:
        #G_succ = G.adj

    inf = float('inf')
    d = dict((u, inf) for u in G)
    d[source] = 0
    pred = {source: None}
    e = G.edges()[0]
    maxNtau = len(G.get_edge_data(e[0],e[1]).keys())-1
    Dtau = 1
    def topo_sort(relabeled):
        """Topologically sort nodes relabeled in the previous round and detect
        negative cycles.
        """
        # List of nodes to scan in this round. Denoted by A in Goldberg and
        # Radzik's paper.
        to_scan = []
        # In the DFS in the loop below, neg_count records for each node the
        # number of edges of negative reduced costs on the path from a DFS root
        # to the node in the DFS forest. The reduced cost of an edge (u, v) is
        # defined as d[u] + weight[u][v] - d[v].
        #
        # neg_count also doubles as the DFS visit marker array.
        neg_count = {}
        
        for u in relabeled:
            # Skip visited nodes.
            if u in neg_count:
                continue
            d_u = d[u]
            # Skip nodes without out-edges of negative reduced costs.
            l_idx= min( maxNtau, m.floor(d_u/Dtau) )
            if all(d_u + get_weight(e, l_idx) >= d[v] for v, e in G_succ[u].items()):
                continue
            # Nonrecursive DFS that inserts nodes reachable from u via edges of
            # nonpositive reduced costs into to_scan in (reverse) topological
            # order.
            
            stack = [(u, iter(G_succ[u].items()))]
            in_stack = set([u])
            neg_count[u] = 0
            while stack:
                u, it = stack[-1]
                try:
                    v, e = next(it)
                except StopIteration:
                    to_scan.append(u)
                    stack.pop()
                    in_stack.remove(u)
                    continue
                l_idx= min( maxNtau, m.floor(d_u/Dtau) )
                t = d[u] + get_weight(e, l_idx)
                d_v = d[v]
                if t <= d_v:
                    is_neg = t < d_v
                    d[v] = t
                    pred[v] = u
                    if v not in neg_count:
                        neg_count[v] = neg_count[u] + int(is_neg)
                        stack.append((v, iter(G_succ[v].items())))
                        in_stack.add(v)
                    elif (v in in_stack and
                          neg_count[u] + int(is_neg) > neg_count[v]):
                        # (u, v) is a back edge, and the cycle formed by the
                        # path v to u and (u, v) contains at least one edge of
                        # negative reduced cost. The cycle must be of negative
                        # cost.
                        raise nx.NetworkXUnbounded(
                            'Negative cost cycle detected.')
        to_scan.reverse()
        return to_scan               
   

    def relax(to_scan):
        """Relax out-edges of relabeled nodes.
        """
        relabeled = set()
        # Scan nodes in to_scan in topological order and relax incident
        # out-edges. Add the relabled nodes to labeled.
        for u in to_scan:
            d_u = d[u]
            l_idx= min( maxNtau, m.floor(d_u/Dtau) )
            kList = []
            for item in G_succ[u].items():
                kList.append((item[0], item[1].get(l_idx).get('weight')))            
            for item in kList:
                v=item[0]
                w_e=item[1]
                #w_e = get_weight(e, l_idx)
                if d_u + w_e < d[v]:
                    d[v] = d_u + w_e
                    pred[v] = u
                    relabeled.add(v)
        return relabeled

    # Set of nodes relabled in the last round of scan operations. Denoted by B
    # in Goldberg and Radzik's paper.
    relabeled = set([source])

    while relabeled:
        to_scan = topo_sort(relabeled)
        relabeled = relax(to_scan)

    d = dict((u, d[u]) for u in pred)
    return pred, d


def bidirectional_dijkstra_tdep(G, source, target, weight='weight'):
    """Dijkstra's algorithm for shortest paths using bidirectional search.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node.

    target : node
       Ending node.

    weight: string, optional (default='weight')
       Edge data key corresponding to the edge weight

    Returns
    -------
    length : number
        Shortest path length.

    Returns a tuple of two dictionaries keyed by node.
    The first dictionary stores distance from the source.
    The second stores the path from the source to that node.

    Raises
    ------
    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G=nx.path_graph(5)
    >>> length,path=nx.bidirectional_dijkstra(G,0,4)
    >>> print(length)
    4
    >>> print(path)
    [0, 1, 2, 3, 4]

    Notes
    -----
    Edge weight attributes must be numerical.
    Distances are calculated as sums of weighted edges traversed.

    In practice  bidirectional Dijkstra is much more than twice as fast as
    ordinary Dijkstra.

    Ordinary Dijkstra expands nodes in a sphere-like manner from the
    source. The radius of this sphere will eventually be the length
    of the shortest path. Bidirectional Dijkstra will expand nodes
    from both the source and the target, making two spheres of half
    this radius. Volume of the first sphere is pi*r*r while the
    others are 2*pi*r/2*r/2, making up half the volume.

    This algorithm is not guaranteed to work if edge weights
    are negative or are floating point numbers
    (overflows and roundoff errors can cause problems).

    See Also
    --------
    shortest_path
    shortest_path_length
    """
    if source == target:
        return (0, [source])
    push = heappush
    pop = heappop
    # Init:   Forward             Backward
    dists  = [{},                {}]  # dictionary of final distances
    paths  = [{source: [source]}, {target: [target]}]  # dictionary of paths
    fringe = [[],                []]  # heap of (distance, node) tuples for
                                      # extracting next node to expand
    seen   = [{source: 0},        {target: 0}]  # dictionary of distances to
                                                # nodes seen
    c = count()
    # initialize fringe heap
    push(fringe[0], (0, next(c), source))
    push(fringe[1], (0, next(c), target))
    # neighs for extracting correct neighbor information
    neighs = [G.successors_iter, G.predecessors_iter]
    #if G.is_directed():
        #neighs = [G.successors_iter, G.predecessors_iter]
    #else:
        #neighs = [G.neighbors_iter, G.neighbors_iter]
    # variables to hold shortest discovered path
    #finaldist = 1e30000
    finalpath = []
    dir = 1
    e = G.edges()[0]
    maxNtau = len(G.get_edge_data(e[0],e[1]).keys())-1
    Dtau = 1
    while fringe[0] and fringe[1]:
        # choose direction
        # dir == 0 is forward direction and dir == 1 is back
        dir = 1 - dir
        # extract closest to expand
        (dist, _, v) = pop(fringe[dir])
        l_idx= min( maxNtau, m.floor(dist/Dtau) )
        G.node[v]['use'] = 1
        if v in dists[dir]:
            # Shortest path to v has already been found
            continue
        # update distance
        dists[dir][v] = dist  # equal to seen[dir][v]
        if v in dists[1 - dir]:
            # if we have scanned v in both directions we are done
            # we have now discovered the shortest path
            return (finaldist, finalpath)

        for w in neighs[dir](v):
            if(dir == 0):  # forward
                #if G.is_multigraph():
                    #minweight = min((dd.get(weight, 1)
                                     #for k, dd in G[v][w].items()))
                #else:
                    #minweight = G[v][w].get(weight, 1)
                minweight = G[v][w][l_idx].get(weight, 1)
                vwLength = dists[dir][v] + minweight  # G[v][w].get(weight,1)
            else:  # back, must remember to change v,w->w,v
                #if G.is_multigraph():
                    #minweight = min((dd.get(weight, 1)
                                     #for k, dd in G[w][v].items()))
                #else:
                    #minweight = G[w][v].get(weight, 1)
                minweight = G[w][v][l_idx].get(weight, 1)
                vwLength = dists[dir][v] + minweight  # G[w][v].get(weight,1)

            #if w in dists[dir]:
                #if vwLength < dists[dir][w]:
                    #raise ValueError(
                        #"Contradictory paths found: negative weights?")
            if w not in seen[dir] or vwLength < seen[dir][w]:
                # relaxing
                seen[dir][w] = vwLength
                push(fringe[dir], (vwLength, next(c), w))
                paths[dir][w] = paths[dir][v] + [w]
                if w in seen[0] and w in seen[1]:
                    # see if this path is better than than the already
                    # discovered shortest path
                    totaldist = seen[0][w] + seen[1][w]
                    if finalpath == [] or finaldist > totaldist:
                        finaldist = totaldist
                        revpath = paths[1][w][:]
                        revpath.reverse()
                        finalpath = paths[0][w] + revpath[1:]
    raise nx.NetworkXNoPath("No path between %s and %s." % (source, target))

def astar_path_tdep(G, source, target, heuristic=None, weight='weight'):
    """Return a list of nodes in a shortest path between source and target
    using the A* ("A-star") algorithm.

    There may be more than one shortest path.  This returns only one.

    Parameters
    ----------
    G : NetworkX graph

    source : node
       Starting node for path

    target : node
       Ending node for path

    heuristic : function
       A function to evaluate the estimate of the distance
       from the a node to the target.  The function takes
       two nodes arguments and must return a number.

    weight: string, optional (default='weight')
       Edge data key corresponding to the edge weight.

    Raises
    ------
    NetworkXNoPath
        If no path exists between source and target.

    Examples
    --------
    >>> G=nx.path_graph(5)
    >>> print(nx.astar_path(G,0,4))
    [0, 1, 2, 3, 4]
    >>> G=nx.grid_graph(dim=[3,3])  # nodes are two-tuples (x,y)
    >>> def dist(a, b):
    ...    (x1, y1) = a
    ...    (x2, y2) = b
    ...    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
    >>> print(nx.astar_path(G,(0,0),(2,2),dist))
    [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]


    See Also
    --------
    shortest_path, dijkstra_path

    """
    #if G.is_multigraph():
        #raise NetworkXError("astar_path() not implemented for Multi(Di)Graphs")

    if heuristic is None:
        # The default heuristic is h=0 - same as Dijkstra's algorithm
        def heuristic(u, v):
            return 0
          

    push = heappush
    pop = heappop

    # The queue stores priority, node, cost to reach, and parent.
    # Uses Python heapq to keep in priority order.
    # Add a counter to the queue to prevent the underlying heap from
    # attempting to compare the nodes themselves. The hash breaks ties in the
    # priority and is guarenteed unique for all nodes in the graph.
    c = count()
    queue = [(0, next(c), source, 0, None)]

    # Maps enqueued nodes to distance of discovered paths and the
    # computed heuristics to target. We avoid computing the heuristics
    # more than once and inserting the node into the queue too many times.
    enqueued = {}
    # Maps explored nodes to parent closest to the source.
    explored = {}
    e = G.edges()[0]
    maxNtau = len(G.get_edge_data(e[0],e[1]).keys())-1
    Dtau = 1
    dTot = 0
    while queue:
        # Pop the smallest item from queue.
        _, __, curnode, dist, parent = pop(queue)
        
        G.node[curnode]['use'] = 1
        l_idx= min( maxNtau, m.floor(dist/Dtau) )

        if curnode == target:
            path = [curnode]
            node = parent
            while node is not None:
                path.append(node)
                G.node[node]['use'] = 0
                node = explored[node]
            path.reverse()
            return dist, path#sum(G[u][v].get(l_idx).get(weight, 1) for u, v in zip(path[:-1], path[1:])), path

        if curnode in explored:
            continue

        explored[curnode] = parent

        for neighbor, w in G[curnode].items():
            if neighbor in explored:
                continue
            ncost = dist + w.get(l_idx).get(weight, 1)
            
            if neighbor in enqueued:
                qcost, h = enqueued[neighbor]
                # if qcost < ncost, a longer path to neighbor remains
                # enqueued. Removing it would need to filter the whole
                # queue, it's better just to leave it there and ignore
                # it when we visit the node a second time.
                if qcost <= ncost:
                    continue
            else:
                h = heuristic(neighbor, target)
            enqueued[neighbor] = ncost, h
            push(queue, (ncost + h, next(c), neighbor, ncost, curnode))

    raise nx.NetworkXNoPath("Node %s not reachable from %s" % (source, target))
