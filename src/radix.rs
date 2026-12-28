//! Radix index over page-sized token blocks.
//!
//! Every node is one cached page and stands for one distinct prefix: the token
//! blocks on the path from its namespace root. Children are keyed by the exact
//! token block, so a lookup hashes and compares each block once and never relies
//! on a hash being unique. The index knows nothing about tensors or reference
//! counts; `Cache` tells it when a node becomes idle (held by nobody but the
//! index), and only idle leaves can be evicted.
use crate::Namespace;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

pub(crate) type NodeId = u32;
type Children = HashMap<Arc<[u32]>, NodeId>;

#[derive(Clone)]
enum Parent {
    Root(Arc<Namespace>),
    Node(NodeId),
}
struct Node {
    page: usize,
    parent: Parent,
    block: Arc<[u32]>,
    children: Children,
    touched: u64,
    idle: bool,
}
#[derive(Default)]
pub(crate) struct RadixIndex {
    roots: HashMap<Arc<Namespace>, Children>,
    nodes: Vec<Option<Node>>,
    vacant: Vec<NodeId>,
    /// Idle leaves ordered by recency; the first element is the next victim.
    evictable: BTreeSet<(u64, NodeId)>,
    idle: usize,
}
impl RadixIndex {
    pub fn len(&self) -> usize {
        self.nodes.len() - self.vacant.len()
    }
    /// Nodes whose page would become free if the index let go of it.
    pub fn idle(&self) -> usize {
        self.idle
    }
    fn node(&self, id: NodeId) -> &Node {
        self.nodes[id as usize].as_ref().expect("live radix node")
    }
    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id as usize].as_mut().expect("live radix node")
    }
    pub fn page(&self, id: NodeId) -> usize {
        self.node(id).page
    }
    /// Page above this one, if any, and the token block this node stands for.
    pub fn edge(&self, id: NodeId) -> (Option<usize>, &[u32]) {
        let node = self.node(id);
        let above = match node.parent {
            Parent::Root(_) => None,
            Parent::Node(p) => Some(self.node(p).page),
        };
        (above, &node.block)
    }
    /// Longest cached continuation of `tokens` below `start` (the namespace root
    /// if none), shallowest node first. A trailing partial block never matches.
    pub fn walk(
        &self,
        namespace: &Namespace,
        start: Option<NodeId>,
        tokens: &[u32],
        block: usize,
    ) -> Vec<NodeId> {
        let mut path = Vec::new();
        let mut children = match start {
            Some(id) => Some(&self.node(id).children),
            None => self.roots.get(namespace),
        };
        for chunk in tokens.chunks_exact(block) {
            let Some(&id) = children.and_then(|c| c.get(chunk)) else {
                break;
            };
            path.push(id);
            children = Some(&self.node(id).children);
        }
        path
    }
    /// Stamp a node and everything above it. Stamping whole paths keeps every
    /// parent at least as recent as its children, so leaf-first order is also
    /// LRU order.
    pub fn touch(&mut self, mut id: NodeId, tick: u64) {
        loop {
            let node = self.node_mut(id);
            let old = std::mem::replace(&mut node.touched, tick);
            let evictable = node.idle && node.children.is_empty();
            let parent = match node.parent {
                Parent::Root(_) => None,
                Parent::Node(p) => Some(p),
            };
            if evictable {
                self.evictable.remove(&(old, id));
                self.evictable.insert((tick, id));
            }
            match parent {
                Some(p) => id = p,
                None => return,
            }
        }
    }
    pub fn set_idle(&mut self, id: NodeId, idle: bool) {
        let node = self.node_mut(id);
        debug_assert_ne!(node.idle, idle);
        node.idle = idle;
        let (leaf, touched) = (node.children.is_empty(), node.touched);
        if idle {
            self.idle += 1;
        } else {
            self.idle -= 1;
        }
        if leaf && idle {
            self.evictable.insert((touched, id));
        } else if leaf {
            self.evictable.remove(&(touched, id));
        }
    }
    /// Add a non-idle leaf. The caller has checked that `block` is absent.
    pub fn insert(
        &mut self,
        namespace: &Namespace,
        parent: Option<NodeId>,
        block: &[u32],
        page: usize,
        tick: u64,
    ) -> NodeId {
        let block: Arc<[u32]> = block.into();
        let id = self.vacant.pop().unwrap_or_else(|| {
            self.nodes.push(None);
            (self.nodes.len() - 1) as NodeId
        });
        let parent = match parent {
            Some(p) => {
                let node = self.node_mut(p);
                debug_assert!(!node.idle, "a publisher holds the whole path");
                node.children.insert(block.clone(), id);
                Parent::Node(p)
            }
            None => {
                let root = match self.roots.get_key_value(namespace) {
                    Some((key, _)) => key.clone(),
                    None => Arc::new(namespace.clone()),
                };
                self.roots
                    .entry(root.clone())
                    .or_default()
                    .insert(block.clone(), id);
                Parent::Root(root)
            }
        };
        self.nodes[id as usize] = Some(Node {
            page,
            parent,
            block,
            children: Children::new(),
            touched: tick,
            idle: false,
        });
        id
    }
    /// Remove the least recently used idle leaf and return its page.
    pub fn evict(&mut self) -> Option<usize> {
        let (_, id) = self.evictable.pop_first()?;
        let node = self.nodes[id as usize].take().expect("evictable node");
        self.vacant.push(id);
        self.idle -= 1;
        match node.parent {
            Parent::Node(p) => {
                let parent = self.node_mut(p);
                parent.children.remove(&node.block);
                if parent.children.is_empty() && parent.idle {
                    let touched = parent.touched;
                    self.evictable.insert((touched, p));
                }
            }
            Parent::Root(namespace) => {
                let children = self.roots.get_mut(&namespace).expect("namespace root");
                children.remove(&node.block);
                // Tenants come and go; an empty root must not outlive its pages.
                if children.is_empty() {
                    self.roots.remove(&namespace);
                }
            }
        }
        Some(node.page)
    }
    /// Forget everything, live or idle, and return the pages the index held.
    pub fn drain(&mut self) -> Vec<usize> {
        let nodes = std::mem::take(self).nodes;
        nodes.into_iter().flatten().map(|n| n.page).collect()
    }
    /// Rebuild every derived field from the node table and compare.
    /// `refs` gives a page's current reference count.
    pub fn audit(&self, block: usize, refs: impl Fn(usize) -> usize) -> bool {
        let mut evictable = BTreeSet::new();
        let mut idle = 0;
        let mut edges = 0;
        for (i, node) in self.nodes.iter().enumerate() {
            let id = i as NodeId;
            let Some(node) = node else { continue };
            let (siblings, ordered) = match &node.parent {
                Parent::Root(ns) => (self.roots.get(ns), true),
                Parent::Node(p) => match self.nodes.get(*p as usize) {
                    // A sequence that holds a page holds every page above it.
                    Some(Some(parent)) => (
                        Some(&parent.children),
                        parent.touched >= node.touched && (node.idle || !parent.idle),
                    ),
                    _ => (None, false),
                },
            };
            if !ordered
                || node.block.len() != block
                || siblings.and_then(|s| s.get(&node.block)) != Some(&id)
                || node.idle != (refs(node.page) == 1)
            {
                return false;
            }
            edges += node.children.len();
            idle += usize::from(node.idle);
            if node.idle && node.children.is_empty() {
                evictable.insert((node.touched, id));
            }
        }
        edges += self.roots.values().map(|c| c.len()).sum::<usize>();
        edges == self.len()
            && idle == self.idle
            && evictable == self.evictable
            && self.roots.values().all(|c| !c.is_empty())
    }
    pub fn pages(&self) -> impl Iterator<Item = (NodeId, usize)> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.as_ref().map(|n| (i as NodeId, n.page)))
    }
}
