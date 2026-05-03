
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>

namespace bpt {

static constexpr int ORDER = 64;
static constexpr int IMAX  = 2 * ORDER + 2;

struct Node {
    bool    is_leaf = false;
    int     n       = 0;
    virtual ~Node() = default;
};

struct InternalNode : Node {
    int64_t keys[IMAX];
    Node*   children[IMAX + 1];
    InternalNode() { is_leaf = false; n = 0; }
};

struct LeafNode : Node {
    int64_t   keys[2 * ORDER + 1];
    LeafNode* next = nullptr;
    LeafNode() { is_leaf = true; n = 0; }
};

class BPTree {
public:
    BPTree()  { root_ = new LeafNode(); mem_bytes_ = sizeof(LeafNode); }
    ~BPTree() { destroy(root_); }

    void insert(int64_t key) {
        SplitResult sr = insert_rec(root_, key);
        if (sr.did_split) {
            InternalNode* nr = new InternalNode();
            mem_bytes_ += sizeof(InternalNode);
            nr->n           = 1;
            nr->keys[0]     = sr.median;
            nr->children[0] = root_;
            nr->children[1] = sr.right;
            root_ = nr;
        }
    }

    bool find(int64_t key) const {
        const LeafNode* leaf = find_leaf(key);
        int pos = lb_leaf(leaf, key);
        return pos < leaf->n && leaf->keys[pos] == key;
    }

    // Returns the total number of times key appears (>1 when duplicates are stored).
    int count_key(int64_t key) const {
        const LeafNode* leaf = find_leaf(key);
        int pos = lb_leaf(leaf, key);
        int count = 0;
        while (leaf) {
            for (int i = pos; i < leaf->n; ++i) {
                if (leaf->keys[i] == key) ++count;
                else if (leaf->keys[i] > key) return count;
            }
            leaf = leaf->next;
            pos = 0;
        }
        return count;
    }

    const LeafNode* lower_bound(int64_t key) const {
        return find_leaf(key);
    }

    size_t memory_bytes() const { return mem_bytes_; }

    int height() const {
        int h = 1; Node* c = root_;
        while (!c->is_leaf) { c = static_cast<InternalNode*>(c)->children[0]; h++; }
        return h;
    }

private:
    Node*  root_      = nullptr;
    size_t mem_bytes_ = 0;

    struct SplitResult { bool did_split; int64_t median; Node* right; };

    SplitResult insert_rec(Node* node, int64_t key) {
        if (node->is_leaf)
            return insert_leaf(static_cast<LeafNode*>(node), key);
        InternalNode* in  = static_cast<InternalNode*>(node);
        int           idx = ub_internal(in, key);
        SplitResult   sr  = insert_rec(in->children[idx], key);
        if (!sr.did_split) return {false, 0, nullptr};
        return insert_internal(in, idx, sr.median, sr.right);
    }

    SplitResult insert_leaf(LeafNode* leaf, int64_t key) {
        int pos = lb_leaf(leaf, key);
        for (int i = leaf->n; i > pos; --i) leaf->keys[i] = leaf->keys[i-1];
        leaf->keys[pos] = key;
        leaf->n++;
        if (leaf->n <= 2 * ORDER) return {false, 0, nullptr};
        LeafNode* right = new LeafNode();
        mem_bytes_ += sizeof(LeafNode);
        int mid     = ORDER;
        right->n    = leaf->n - mid;
        std::memcpy(right->keys, leaf->keys + mid, right->n * sizeof(int64_t));
        right->next = leaf->next;
        leaf->next  = right;
        leaf->n     = mid;
        return {true, right->keys[0], right};
    }

    SplitResult insert_internal(InternalNode* in, int idx, int64_t median, Node* right) {
        for (int i = in->n; i > idx; --i) {
            in->keys[i]       = in->keys[i-1];
            in->children[i+1] = in->children[i];
        }
        in->keys[idx]       = median;
        in->children[idx+1] = right;
        in->n++;
        if (in->n <= 2 * ORDER) return {false, 0, nullptr};
        InternalNode* ri  = new InternalNode();
        mem_bytes_ += sizeof(InternalNode);
        int     mid    = ORDER;
        int64_t pushup = in->keys[mid];
        ri->n = in->n - mid - 1;
        std::memcpy(ri->keys,     in->keys     + mid + 1,  ri->n       * sizeof(int64_t));
        std::memcpy(ri->children, in->children + mid + 1, (ri->n + 1) * sizeof(Node*));
        in->n = mid;
        return {true, pushup, ri};
    }

    const LeafNode* find_leaf(int64_t key) const {
        const Node* cur = root_;
        while (!cur->is_leaf) {
            const InternalNode* in = static_cast<const InternalNode*>(cur);
            cur = in->children[ub_internal(in, key)];
        }
        return static_cast<const LeafNode*>(cur);
    }

    static int lb_leaf(const LeafNode* leaf, int64_t key) {
        return (int)(std::lower_bound(leaf->keys, leaf->keys + leaf->n, key) - leaf->keys);
    }
    static int ub_internal(const InternalNode* in, int64_t key) {
        return (int)(std::upper_bound(in->keys, in->keys + in->n, key) - in->keys);
    }

    void destroy(Node* node) {
        if (!node) return;
        if (!node->is_leaf) {
            InternalNode* in = static_cast<InternalNode*>(node);
            for (int i = 0; i <= in->n; ++i) destroy(in->children[i]);
        }
        delete node;
    }
};

} // namespace bpt
