import math
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
import time

# Lecture d'un fichier .tsp de TSPLIB
def read_tsp_file(filename):
    coords = []
    with open(filename, 'r') as f:
        node_section = False
        for line in f:
            line = line.strip()
            if line == "NODE_COORD_SECTION":
                node_section = True
                continue
            if line == "EOF":
                break
            if node_section:
                parts = line.split()
                x = float(parts[1])
                y = float(parts[2])
                coords.append((x, y))
    return coords

# Modelisation

# Calcul de la distance euclidienne
def euclidean_distance(a, b):
    return int(math.hypot(a[0] - b[0], a[1] - b[1]))


# Création de la matrice des distances
def create_distance_matrix(coords):
    n = len(coords)
    dist_matrix = [[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dist_matrix[i][j] = euclidean_distance(coords[i], coords[j])
    return dist_matrix


# Résolution du TSP avec OR-Tools (en méthode incomplète)
def solve_tsp_incomplete(distance_matrix,
                         first_solution,
                         metaheuristic,
                         time_limit_sec=10):

    n = len(distance_matrix)

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = first_solution
    search_parameters.local_search_metaheuristic = metaheuristic
    search_parameters.time_limit.seconds = time_limit_sec
    search_parameters.log_search = False

    start_time = time.time()
    solution = routing.SolveWithParameters(search_parameters)
    end_time = time.time()

    if solution:
        index = routing.Start(0)
        tour = []
        total_distance = 0
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            tour.append(node)
            next_index = solution.Value(routing.NextVar(index))
            total_distance += routing.GetArcCostForVehicle(index, next_index, 0)
            index = next_index
        tour.append(manager.IndexToNode(index))

        return {
            "tour": tour,
            "distance": total_distance,
            "time": end_time - start_time
        }
    else:
        return None

if __name__ == "__main__":
    tsp_file = "tsplib-master/eil51.tsp"  # chemin vers le fichier choisi
    coords = read_tsp_file(tsp_file)
    distance_matrix = create_distance_matrix(coords)

    experiments = [
        ("Cheapest Arc + GLS",
         routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
         routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH),

        ("Cheapest Arc + Simulated Annealing",
         routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
         routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING),

        ("Cheapest Arc + Tabu Search",
         routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
         routing_enums_pb2.LocalSearchMetaheuristic.TABU_SEARCH),
        
        ("FIRST_UNBOUND_MIN_VALUE + GLS",
         routing_enums_pb2.FirstSolutionStrategy.FIRST_UNBOUND_MIN_VALUE,
         routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH),

        ("FIRST_UNBOUND_MIN_VALUE + Simulated Annealing",
         routing_enums_pb2.FirstSolutionStrategy.FIRST_UNBOUND_MIN_VALUE,
         routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING),

        ("FIRST_UNBOUND_MIN_VALUE + Tabu Search",
         routing_enums_pb2.FirstSolutionStrategy.FIRST_UNBOUND_MIN_VALUE,
         routing_enums_pb2.LocalSearchMetaheuristic.TABU_SEARCH)
    ]

    for name, first_sol, meta in experiments:
        print("\n==============================")
        print(name)
        result = solve_tsp_incomplete(distance_matrix,
                                      first_sol,
                                      meta,
                                      time_limit_sec=5)
        print(f"Distance totale : {result['distance']}")
        print(f"Temps (s)       : {result['time']:.2f}")
