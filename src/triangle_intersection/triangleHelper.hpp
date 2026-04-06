#ifndef TRIANGLE_HELPER_H
#define TRIANGLE_HELPER_H
// #include "common.hpp"


#include <Eigen/Core>
#include <functional>
#include <vector>
#include <map>
#include <unordered_map>
#include <utility>

// ViewerDataSimple structure (assuming minimal required members based on usage)
struct ViewerDataSimple {
    Eigen::MatrixXd V; // Vertices
    Eigen::MatrixXi F; // Faces

    // Constructor
    ViewerDataSimple(const Eigen::MatrixXd& V, const Eigen::MatrixXi& F) : V(V), F(F) {}
};

extern double total_time_spent_overlap;



// A helper structure to store an undirected edge as a canonical pair (min, max).
struct Edge
{
    int v1;
    int v2;
    
    Edge(int a, int b)
    {
        // Store in a consistent order
        if(a < b)
        {
            v1 = a; 
            v2 = b;
        }
        else
        {
            v1 = b;
            v2 = a;
        }
    }
    
    // We need equality and hash for use in std::unordered_map
    bool operator==(const Edge& other) const
    {
        return (v1 == other.v1 && v2 == other.v2);
    }
};

struct EdgeHash
{
    std::size_t operator()(const Edge& e) const
    {
        // A simple combination hash for two integers
        // (there are better ways, but this is usually sufficient)
        auto h1 = std::hash<int>()(e.v1);
        auto h2 = std::hash<int>()(e.v2);
        // Combine
        // (this is the Boost::hash_combine approach)
        h1 ^= h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
        return h1;
    }
};

// Function declarations
int orientation(Eigen::Vector3d p, Eigen::Vector3d q, Eigen::Vector3d r);

bool edgeEdgeIntersection(Eigen::Vector3d p1, Eigen::Vector3d q1, 
                         Eigen::Vector3d p2, Eigen::Vector3d q2, bool allow_common_endpoints = true);

bool onSegment(Eigen::Vector3d p, Eigen::Vector3d q, Eigen::Vector3d r);

bool pointOnTriangle(Eigen::Vector3d pt, Eigen::Vector3d v1, 
                    Eigen::Vector3d v2, Eigen::Vector3d v3);

bool pointInTriangle(Eigen::Vector3d pt, Eigen::Vector3d v1, 
                    Eigen::Vector3d v2, Eigen::Vector3d v3);


int countEdgeIntersections(const std::vector<Eigen::Vector3d> &T1, const std::vector<Eigen::Vector3d> &T2);

bool checkTriangleTriangleIntersection(std::vector<Eigen::Vector3d> T1, 
                                     std::vector<Eigen::Vector3d> T2, std::pair<int, int>* counts=nullptr);
void barycentricCoordinates(const Eigen::Vector3d& A, const Eigen::Vector3d& B, const Eigen::Vector3d& C, const Eigen::Vector3d& P, double& alpha, double& beta, double& gamma);

double computeOverlapingTrianglesFast(const Eigen::MatrixXd& V, const Eigen::MatrixXi& F, std::vector<std::pair<int,int>>& overlappingTriangles_return);

int resolveOverlappingTriangles(Eigen::MatrixXd & V,  const Eigen::MatrixXi & F,  std::vector<std::pair<int,int>> & overlappingTriangles);  


#endif
