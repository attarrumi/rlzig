// example_gridworld.zig
const std = @import("std");
const rl = @import("rlzig");

// Define state and action types for GridWorld
const GridState = rl.State(struct {
    x: i32,
    y: i32,
});

const GridAction = rl.Action(enum {
    up,
    down,
    left,
    right,
});

// GridWorld Environment Implementation
const GridWorld = struct {
    const Self = @This();

    width: i32,
    height: i32,
    current_state: GridState,
    goal: GridState,
    obstacles: []const GridState,
    allocator: std.mem.Allocator,

    // Valid actions array
    valid_actions: [4]GridAction,

    pub fn init(allocator: std.mem.Allocator, width: i32, height: i32) !*Self {
        const self = try allocator.create(Self);
        self.* = Self{
            .width = width,
            .height = height,
            .current_state = GridState{ .data = .{ .x = 0, .y = 0 } },
            .goal = GridState{ .data = .{ .x = width - 1, .y = height - 1 } },
            .obstacles = &[_]GridState{},
            .allocator = allocator,
            .valid_actions = [_]GridAction{
                GridAction{ .data = .up },
                GridAction{ .data = .down },
                GridAction{ .data = .left },
                GridAction{ .data = .right },
            },
        };
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.allocator.destroy(self);
    }

    pub fn reset(env: *rl.Environment(GridState, GridAction)) GridState {
        const self: *Self = @ptrCast(@alignCast(env.data));
        self.current_state = GridState{ .data = .{ .x = 0, .y = 0 } };
        return self.current_state;
    }

    pub fn step(env: *rl.Environment(GridState, GridAction), action: GridAction) rl.Environment(GridState, GridAction).StepResult {
        const self: *Self = @ptrCast(@alignCast(env.data));

        var new_x = self.current_state.data.x;
        var new_y = self.current_state.data.y;

        switch (action.data) {
            .up => new_y -= 1,
            .down => new_y += 1,
            .left => new_x -= 1,
            .right => new_x += 1,
        }

        // Check boundaries
        new_x = @max(0, @min(new_x, self.width - 1));
        new_y = @max(0, @min(new_y, self.height - 1));

        const new_state = GridState{ .data = .{ .x = new_x, .y = new_y } };

        // Check if hit obstacle
        for (self.obstacles) |obstacle| {
            if (new_state.equals(obstacle)) {
                // Stay in current position and get penalty
                return .{
                    .next_state = self.current_state,
                    .reward = -10.0,
                    .done = false,
                };
            }
        }

        self.current_state = new_state;

        // Check if reached goal
        if (new_state.equals(self.goal)) {
            return .{
                .next_state = new_state,
                .reward = 100.0,
                .done = true,
            };
        }

        // Normal step penalty
        return .{
            .next_state = new_state,
            .reward = -1.0,
            .done = false,
        };
    }

    pub fn getValidActions(env: *rl.Environment(GridState, GridAction), state: GridState) []const GridAction {
        _ = state;
        const self: *Self = @ptrCast(@alignCast(env.data));

        return &self.valid_actions;
    }

    pub fn render(env: *rl.Environment(GridState, GridAction)) void {
        const self: *Self = @ptrCast(@alignCast(env.data));

        std.debug.print("\n", .{});
        for (0..@intCast(self.height)) |y| {
            for (0..@intCast(self.width)) |x| {
                const pos = GridState{ .data = .{ .x = @intCast(x), .y = @intCast(y) } };

                if (pos.equals(self.current_state)) {
                    std.debug.print("A ", .{});
                } else if (pos.equals(self.goal)) {
                    std.debug.print("G ", .{});
                } else {
                    var is_obstacle = false;
                    for (self.obstacles) |obstacle| {
                        if (pos.equals(obstacle)) {
                            is_obstacle = true;
                            break;
                        }
                    }
                    if (is_obstacle) {
                        std.debug.print("X ", .{});
                    } else {
                        std.debug.print(". ", .{});
                    }
                }
            }
            std.debug.print("\n", .{});
        }
    }

    pub fn toEnvironment(self: *Self) rl.Environment(GridState, GridAction) {
        return .{
            .resetFn = reset,
            .stepFn = step,
            .getValidActionsFn = getValidActions,
            .renderFn = render,
            .data = self,
        };
    }
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    // Initialize random
    var prng = std.Random.DefaultPrng.init(0);
    const random = prng.random();

    // Create environment
    var grid_world = try GridWorld.init(allocator, 5, 5);
    defer grid_world.deinit();

    var env = grid_world.toEnvironment();

    // Create Q-Learning agent
    var agent = try rl.QLearningAgent(GridState, GridAction).init(
        allocator,
        0.1, // learning rate
        0.9, // discount factor
        0.3, // epsilon
        random,
    );
    defer agent.deinit();

    // Train agent
    try agent.train(&env, 1000, 100);

    // Test trained agent
    std.debug.print("\n=== Testing Trained Agent ===\n", .{});
    var test_state = env.reset();
    env.render();

    for (0..20) |_| {
        const actions = env.getValidActions(test_state);
        // Use greedy policy for testing (epsilon = 0)
        const action = agent.q_table.getBestAction(test_state, actions) orelse break;

        const result = env.step(action);
        test_state = result.next_state;

        std.debug.print("Action: {any}, Reward: {d:.1}\n", .{ action.data, result.reward });
        env.render();

        if (result.done) {
            std.debug.print("Goal reached!\n", .{});
            break;
        }
    }
}
