//
//  ContentView.swift
//  TodoListApp
//
//  Created by Ananya  Ruia  on 12/12/26.
//

import SwiftUI

struct Task: Identifiable {
    let id = UUID()
    var title: String
    var done: Bool
}

struct ContentView: View {
    @State private var tasks: [Task] = []
    @State private var newTask: String = ""

    var body: some View {
        VStack {
            TextField("New task", text: $newTask)
                .padding()
                .frame(maxWidth: .infinity)
                .background(Color(.systemGray6))
                .cornerRadius(8)

            List {
                ForEach($tasks) { $task in
                    HStack {
                        Text(task.title)
                        Spacer()
                        Toggle("", isOn: $task.done)
                    }
                }
                .onDelete { indexSet in
                    tasks.remove(at: indexSet.first!)
                }
            }

            Button("Add") {
                if !newTask.trimmingCharacters(in: .whitespaces).isEmpty {
                    tasks.append(Task(title: newTask, done: false))
                    newTask = ""
                }
            }
            .padding()
        }
        .padding()
    }
}

#Preview {
    ContentView()
}