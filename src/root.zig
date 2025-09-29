// rl.zig - Reinforcement Learning Framework
const std = @import("std");
const math = std.math;
const Allocator = std.mem.Allocator;
const Random = std.Random;
const ArrayList = std.ArrayList;

// Generic State interface
pub fn State(comptime T: type) type {
    return struct {
        data: T,

        pub fn equals(self: @This(), other: @This()) bool {
            return std.meta.eql(self.data, other.data);
        }

        pub fn hash(self: @This()) u64 {
            var hasher = std.hash.Wyhash.init(0);
            std.hash.autoHashStrat(&hasher, self.data, .Deep);
            return hasher.final();
        }
    };
}

// Generic Action interface
pub fn Action(comptime T: type) type {
    return struct {
        data: T,

        pub fn equals(self: @This(), other: @This()) bool {
            return std.meta.eql(self.data, other.data);
        }
    };
}

// Experience replay buffer for storing transitions
pub fn ExperienceReplay(comptime S: type, comptime A: type) type {
    return struct {
        const Self = @This();

        pub const Transition = struct {
            state: S,
            action: A,
            reward: f32,
            next_state: S,
            done: bool,
        };

        buffer: ArrayList(Transition),
        capacity: usize,
        allocator: Allocator,

        pub fn init(allocator: Allocator, capacity: usize) !Self {
            return Self{
                .buffer = ArrayList(Transition).init(allocator),
                .capacity = capacity,
                .allocator = allocator,
            };
        }

        pub fn deinit(self: *Self) void {
            self.buffer.deinit();
        }

        pub fn add(self: *Self, transition: Transition) !void {
            if (self.buffer.items.len >= self.capacity) {
                _ = self.buffer.orderedRemove(0);
            }
            try self.buffer.append(transition);
        }

        pub fn sample(self: *Self, batch_size: usize, random: Random) ![]Transition {
            const size = @min(batch_size, self.buffer.items.len);
            var batch = try self.allocator.alloc(Transition, size);

            for (0..size) |i| {
                const idx = random.intRangeAtMost(usize, 0, self.buffer.items.len - 1);
                batch[i] = self.buffer.items[idx];
            }

            return batch;
        }
    };
}

// Q-Table for tabular Q-Learning
pub fn QTable(comptime S: type, comptime A: type) type {
    return struct {
        const Self = @This();
        const StateActionPair = struct {
            state: S,
            action: A,
        };

        values: std.AutoHashMap(StateActionPair, f32),
        allocator: Allocator,
        default_value: f32,

        pub fn init(allocator: Allocator, default_value: f32) Self {
            return Self{
                .values = std.AutoHashMap(StateActionPair, f32).init(allocator),
                .allocator = allocator,
                .default_value = default_value,
            };
        }

        pub fn deinit(self: *Self) void {
            self.values.deinit();
        }

        pub fn get(self: *Self, state: S, action: A) f32 {
            const key = StateActionPair{ .state = state, .action = action };
            return self.values.get(key) orelse self.default_value;
        }

        pub fn set(self: *Self, state: S, action: A, value: f32) !void {
            const key = StateActionPair{ .state = state, .action = action };
            try self.values.put(key, value);
        }

        pub fn update(self: *Self, state: S, action: A, delta: f32, learning_rate: f32) !void {
            const current = self.get(state, action);
            try self.set(state, action, current + learning_rate * delta);
        }

        pub fn getBestAction(self: *Self, state: S, actions: []const A) ?A {
            if (actions.len == 0) return null;

            var best_action = actions[0];
            var best_value = self.get(state, actions[0]);

            for (actions[1..]) |action| {
                const value = self.get(state, action);
                if (value > best_value) {
                    best_value = value;
                    best_action = action;
                }
            }

            return best_action;
        }
    };
}

// Environment interface
pub fn Environment(comptime S: type, comptime A: type) type {
    return struct {
        const Self = @This();

        pub const StepResult = struct {
            next_state: S,
            reward: f32,
            done: bool,
            info: ?*anyopaque = null,
        };

        // Function pointers for environment methods
        resetFn: *const fn (self: *Self) S,
        stepFn: *const fn (self: *Self, action: A) StepResult,
        getValidActionsFn: *const fn (self: *Self, state: S) []const A,
        renderFn: ?*const fn (self: *Self) void = null,

        // Environment specific data
        data: *anyopaque,

        pub fn reset(self: *Self) S {
            return self.resetFn(self);
        }

        pub fn step(self: *Self, action: A) StepResult {
            return self.stepFn(self, action);
        }

        pub fn getValidActions(self: *Self, state: S) []const A {
            return self.getValidActionsFn(self, state);
        }

        pub fn render(self: *Self) void {
            if (self.renderFn) |renderFunc| {
                renderFunc(self);
            }
        }
    };
}

// Epsilon-Greedy Policy
pub fn EpsilonGreedyPolicy(comptime S: type, comptime A: type) type {
    return struct {
        const Self = @This();

        epsilon: f32,
        random: Random,

        pub fn init(epsilon: f32, random: Random) Self {
            return Self{
                .epsilon = epsilon,
                .random = random,
            };
        }

        pub fn selectAction(self: *Self, q_values: *QTable(S, A), state: S, actions: []const A) ?A {
            if (actions.len == 0) return null;

            if (self.random.float(f32) < self.epsilon) {
                // Exploration: random action
                const idx = self.random.intRangeAtMost(usize, 0, actions.len - 1);
                return actions[idx];
            } else {
                // Exploitation: best action
                return q_values.getBestAction(state, actions);
            }
        }

        pub fn decay(self: *Self, decay_rate: f32, min_epsilon: f32) void {
            self.epsilon = @max(self.epsilon * decay_rate, min_epsilon);
        }
    };
}

// Q-Learning Agent
pub fn QLearningAgent(comptime S: type, comptime A: type) type {
    return struct {
        const Self = @This();

        q_table: QTable(S, A),
        policy: EpsilonGreedyPolicy(S, A),
        learning_rate: f32,
        discount_factor: f32,
        allocator: Allocator,

        pub fn init(
            allocator: Allocator,
            learning_rate: f32,
            discount_factor: f32,
            epsilon: f32,
            random: Random,
        ) !Self {
            return Self{
                .q_table = QTable(S, A).init(allocator, 0.0),
                .policy = EpsilonGreedyPolicy(S, A).init(epsilon, random),
                .learning_rate = learning_rate,
                .discount_factor = discount_factor,
                .allocator = allocator,
            };
        }

        pub fn deinit(self: *Self) void {
            self.q_table.deinit();
        }

        pub fn selectAction(self: *Self, state: S, actions: []const A) ?A {
            return self.policy.selectAction(&self.q_table, state, actions);
        }

        pub fn learn(
            self: *Self,
            state: S,
            action: A,
            reward: f32,
            next_state: S,
            next_actions: []const A,
            done: bool,
        ) !void {
            const current_q = self.q_table.get(state, action);

            var target: f32 = reward;
            if (!done and next_actions.len > 0) {
                if (self.q_table.getBestAction(next_state, next_actions)) |best_next_action| {
                    const max_next_q = self.q_table.get(next_state, best_next_action);
                    target += self.discount_factor * max_next_q;
                }
            }

            const delta = target - current_q;
            try self.q_table.update(state, action, delta, self.learning_rate);
        }

        pub fn train(
            self: *Self,
            env: *Environment(S, A),
            episodes: usize,
            max_steps: usize,
        ) !void {
            for (0..episodes) |episode| {
                var state = env.reset();
                var total_reward: f32 = 0;

                for (0..max_steps) |_| {
                    const actions = env.getValidActions(state);
                    const action = self.selectAction(state, actions) orelse break;

                    const result = env.step(action);
                    const next_actions = env.getValidActions(result.next_state);

                    try self.learn(
                        state,
                        action,
                        result.reward,
                        result.next_state,
                        next_actions,
                        result.done,
                    );

                    total_reward += result.reward;
                    state = result.next_state;

                    if (result.done) break;
                }

                // Decay epsilon after each episode
                self.policy.decay(0.995, 0.01);

                if (episode % 100 == 0) {
                    std.debug.print("Episode {}: Total Reward = {d:.2}\n", .{ episode, total_reward });
                }
            }
        }
    };
}

// SARSA Agent
pub fn SARSAAgent(comptime S: type, comptime A: type) type {
    return struct {
        const Self = @This();

        q_table: QTable(S, A),
        policy: EpsilonGreedyPolicy(S, A),
        learning_rate: f32,
        discount_factor: f32,
        allocator: Allocator,

        pub fn init(
            allocator: Allocator,
            learning_rate: f32,
            discount_factor: f32,
            epsilon: f32,
            random: Random,
        ) !Self {
            return Self{
                .q_table = QTable(S, A).init(allocator, 0.0),
                .policy = EpsilonGreedyPolicy(S, A).init(epsilon, random),
                .learning_rate = learning_rate,
                .discount_factor = discount_factor,
                .allocator = allocator,
            };
        }

        pub fn deinit(self: *Self) void {
            self.q_table.deinit();
        }

        pub fn selectAction(self: *Self, state: S, actions: []const A) ?A {
            return self.policy.selectAction(&self.q_table, state, actions);
        }

        pub fn learn(
            self: *Self,
            state: S,
            action: A,
            reward: f32,
            next_state: S,
            next_action: A,
            done: bool,
        ) !void {
            const current_q = self.q_table.get(state, action);

            var target: f32 = reward;
            if (!done) {
                const next_q = self.q_table.get(next_state, next_action);
                target += self.discount_factor * next_q;
            }

            const delta = target - current_q;
            try self.q_table.update(state, action, delta, self.learning_rate);
        }
    };
}
