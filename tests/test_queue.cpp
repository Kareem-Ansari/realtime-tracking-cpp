// Tests for BoundedQueue, including several threads at once. Build with
// -DSANITIZE_THREAD=ON to have ThreadSanitizer check these runs for data races.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#include "bounded_queue.hpp"

static int failures = 0;
#define CHECK(cond)                                               \
    do {                                                          \
        if (!(cond)) {                                            \
            std::printf("FAILED line %d: %s\n", __LINE__, #cond); \
            ++failures;                                           \
        }                                                         \
    } while (0)

using Queue = BoundedQueue<int>;

static void test_fifo_order() {
    Queue q(4, Queue::Overflow::Block);
    for (int i = 1; i <= 3; ++i) CHECK(q.push(i));
    CHECK(q.size() == 3);
    CHECK(*q.pop() == 1);  // first in, first out
    CHECK(*q.pop() == 2);
    CHECK(*q.pop() == 3);
    CHECK(q.size() == 0);
}

static void test_drop_oldest() {
    Queue q(3, Queue::Overflow::DropOldest);
    for (int i = 1; i <= 5; ++i) CHECK(q.push(i));  // never blocks
    CHECK(q.size() == 3);
    CHECK(q.dropped() == 2);
    CHECK(*q.pop() == 3);  // 1 and 2 were dropped; the newest three remain
    CHECK(*q.pop() == 4);
    CHECK(*q.pop() == 5);
}

static void test_close() {
    Queue q(2, Queue::Overflow::Block);
    q.push(7);
    q.close();
    CHECK(!q.push(8));          // closed: nothing more accepted
    CHECK(*q.pop() == 7);       // what was queued can still be read
    CHECK(!q.pop().has_value()); // then pop reports the end
}

static void test_close_wakes_a_waiting_pop() {
    Queue q(2, Queue::Overflow::Block);
    std::atomic<bool> returned{false};
    std::thread consumer([&] {
        CHECK(!q.pop().has_value());  // blocks: the queue is empty
        returned = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!returned);  // still waiting
    q.close();
    consumer.join();
    CHECK(returned);
}

static void test_block_waits_for_space() {
    Queue q(1, Queue::Overflow::Block);
    q.push(1);
    std::atomic<bool> pushed{false};
    std::thread producer([&] {
        q.push(2);  // blocks: the queue is full
        pushed = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!pushed);
    CHECK(*q.pop() == 1);  // makes room
    producer.join();
    CHECK(pushed);
    CHECK(*q.pop() == 2);
    CHECK(q.dropped() == 0);
}

// Several producers and consumers at once. With Block nothing may be lost or
// duplicated; with DropOldest every item must be either received or counted as dropped.
static void stress(Queue::Overflow policy) {
    const int producers = 4, consumers = 3, per_producer = 20000;
    Queue q(8, policy);
    std::atomic<long> received{0}, sum{0};

    std::vector<std::thread> threads;
    for (int c = 0; c < consumers; ++c) {
        threads.emplace_back([&] {
            while (auto item = q.pop()) {
                ++received;
                sum += *item;
            }
        });
    }
    std::vector<std::thread> makers;
    for (int p = 0; p < producers; ++p) {
        makers.emplace_back([&] {
            for (int i = 1; i <= per_producer; ++i) q.push(i);
        });
    }
    for (auto& t : makers) t.join();
    q.close();
    for (auto& t : threads) t.join();

    const long pushed = static_cast<long>(producers) * per_producer;
    CHECK(received + static_cast<long>(q.dropped()) == pushed);
    if (policy == Queue::Overflow::Block) {
        CHECK(q.dropped() == 0);
        const long expected_sum = static_cast<long>(producers) * per_producer * (per_producer + 1L) / 2;
        CHECK(sum == expected_sum);  // every value arrived exactly once
    }
}

int main() {
    test_fifo_order();
    test_drop_oldest();
    test_close();
    test_close_wakes_a_waiting_pop();
    test_block_waits_for_space();
    stress(Queue::Overflow::Block);
    stress(Queue::Overflow::DropOldest);
    if (failures == 0) std::printf("All queue tests passed\n");
    return failures == 0 ? 0 : 1;
}
